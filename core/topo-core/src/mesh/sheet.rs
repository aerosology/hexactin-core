//! A free mesh of a single layer of cells between two planes. Every displacement is the sum of an even one, by which
//! both planes move alike (along them by the same, across them by opposite amounts), and an odd one, the other way round.
//! Where the planes do not differ, both are independent. One plane then stands for both, and [`Fronts`] solves for it.

use super::sorted::{NONE, Sorted};
use super::sparse::Graph;
use crate::fronts::{Fronts, LEAF, Part};
use crate::job::{Context, JobError, try_vec};
use crate::pool::Pool;
use crate::vector::change;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Of the thickness: how far a node may lie beside its place.
const EVEN: f64 = 1e-6;
/// What differs by less than this share between the planes is the same on both.
const SAME: f64 = 1e-8;

/// The nodes of such a mesh, and the order in which to eliminate them.
pub struct Layer {
    /// The axis across the planes
    pub across: usize,
    /// The nodes in the lower and in the upper plane that belong together
    pub pairs: Vec<[u32; 2]>,
    /// By node: its pair, and whether it is the upper one
    pair: Vec<(u32, bool)>,
    parts: Vec<Part>,
}

impl Layer {
    /// `None` for any other mesh.
    pub fn new(mesh: &Sorted, graph: &Graph) -> Option<Self> {
        let points = &mesh.points;
        let (across, low, high) = (0..3).find_map(|axis| {
            let along = || points.iter().map(|x| x[axis]);
            let (low, high) = (along().fold(f64::MAX, f64::min), along().fold(f64::MIN, f64::max));
            let near = EVEN * (high - low);
            let even = along().all(|x| x - low <= near || high - x <= near);
            (high > low && even).then_some((axis, low, high))
        })?;
        let near = EVEN * (high - low);
        let is_high = |node: u32| high - points[node as usize][across] <= near;
        let mut other = try_vec(NONE, points.len()).ok()?;
        for cell in 0..mesh.cells() {
            let corners = mesh.corners(cell);
            for &a in corners {
                let x = points[a as usize];
                let above = |b: &&u32| {
                    let y = points[**b as usize];
                    is_high(**b) != is_high(a) && (0..3).all(|c| c == across || (x[c] - y[c]).abs() <= near)
                };
                let b = *corners.iter().find(above)?;
                if other[a as usize] != NONE && other[a as usize] != b {
                    return None;
                }
                other[a as usize] = b;
            }
        }
        let (mut pairs, mut pair) = (vec![], try_vec((NONE, false), points.len()).ok()?);
        for a in (0..points.len() as u32).filter(|a| !is_high(*a)) {
            let b = other[a as usize];
            if other[b as usize] != a {
                return None;
            }
            pair[a as usize] = (pairs.len() as u32, false);
            pair[b as usize] = (pairs.len() as u32, true);
            pairs.push([a, b]);
        }
        let axes = [(across + 1) % 3, (across + 2) % 3];
        let places: Vec<[f64; 2]> = pairs
            .iter()
            .map(|[a, _]| axes.map(|axis| points[*a as usize][axis]))
            .collect();
        let mut cutter = Cutter {
            places: &places,
            around: &|p: u32| {
                let nodes = pairs[p as usize];
                nodes
                    .into_iter()
                    .flat_map(|node| graph.full.columns(node as usize))
                    .map(|node| pair[*node as usize].0)
                    .collect()
            },
            state: try_vec(Place::Open, pairs.len()).ok()?,
            parts: vec![],
        };
        cutter.cut((0..pairs.len() as u32).collect());
        let parts = cutter.parts;
        Some(Self {
            across,
            pairs,
            pair,
            parts,
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Place {
    Open,
    /// On the far side of the current cut
    Far,
    Eliminated,
}

struct Cutter<'a> {
    places: &'a [[f64; 2]],
    around: &'a dyn Fn(u32) -> Vec<u32>,
    state: Vec<Place>,
    parts: Vec<Part>,
}

impl Cutter<'_> {
    /// Returns the part of all these nodes, which must not be empty.
    fn cut(&mut self, mut all: Vec<u32>) -> usize {
        let size = all.len();
        let mut children = vec![];
        if size > LEAF {
            let widths = [0, 1].map(|axis| {
                let along = || all.iter().map(|p| self.places[*p as usize][axis]);
                along().fold(f64::MIN, f64::max) - along().fold(f64::MAX, f64::min)
            });
            let axis = usize::from(widths[1] > widths[0]);
            let key = |p: &u32| (self.places[*p as usize][axis], self.places[*p as usize][1 - axis]);
            all.sort_unstable_by(|p, q| {
                let ((a, b), (c, d)) = (key(p), key(q));
                a.total_cmp(&c).then(b.total_cmp(&d)).then(p.cmp(q))
            });
            let far = all.split_off(size / 2);
            far.iter().for_each(|p| self.state[*p as usize] = Place::Far);
            let (line, near): (Vec<u32>, Vec<u32>) = all
                .into_iter()
                .partition(|p| (self.around)(*p).iter().any(|q| self.state[*q as usize] == Place::Far));
            far.iter().for_each(|p| self.state[*p as usize] = Place::Open);
            all = line;
            children.extend(
                [near, far]
                    .into_iter()
                    .filter(|side| !side.is_empty())
                    .map(|side| self.cut(side)),
            );
        }
        let own = all.len();
        all.iter().for_each(|p| self.state[*p as usize] = Place::Eliminated);
        let mut rest: Vec<u32> = all.iter().flat_map(|p| (self.around)(*p)).collect();
        rest.extend(children.iter().flat_map(|child: &usize| {
            let Part { nodes, own, .. } = &self.parts[*child];
            &nodes[*own..]
        }));
        rest.retain(|p| self.state[*p as usize] != Place::Eliminated);
        rest.sort_unstable();
        rest.dedup();
        all.extend(rest);
        self.parts.push(Part {
            nodes: all,
            own,
            children,
            size,
        });
        self.parts.len() - 1
    }
}

/// An unknown of a pair: the component of both nodes, and whether the upper one moves the other way when both planes move
/// alike.
pub type Unknown = (usize, bool);

/// The entries of the matrix between two pairs, or of one with itself
struct Between {
    pairs: [u32; 2],
    /// Which nodes of the front these are.
    at: [u32; 2],
    /// Low to low, high to high, low to high and high to low: the stored block, and whether its rows belong to the first
    /// pair.
    blocks: [(u32, bool); 4],
}

/// Which node of its pair each of [`Between::blocks`] has in its rows and in its columns
const NODES: [[usize; 2]; 4] = [[0, 0], [1, 1], [0, 1], [1, 0]];

/// A symmetric matrix on such a mesh, in blocks of `B` components.
pub struct Sheet<const B: usize> {
    layer: Arc<Layer>,
    even: Half,
    /// From the first load that needs it, as it takes as much time as the other
    odd: Option<Half>,
    with_odd: bool,
    /// By front
    entries: Vec<Vec<Between>>,
    /// By pair: the stored block of its lower node with itself
    own: Vec<u32>,
    /// `each` for every pair
    unknowns: Vec<Unknown>,
    each: usize,
    x: Vec<f32>,
}

/// The matrix for the even or for the odd part
struct Half {
    /// Of the upper node, for an [`Unknown`] with the same displacement in both planes
    sign: f64,
    fronts: Fronts,
    state: State,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// Not factorized yet for the current matrix
    New,
    /// The planes differ, so the odd part is never zero.
    Mixed,
    Ready,
    Failed,
}

impl Half {
    fn new(layer: &Layer, each: usize, sign: f64) -> Option<Self> {
        Some(Self {
            sign,
            fronts: Fronts::new(layer.pairs.len(), each, &layer.parts)?,
            state: State::New,
        })
    }
}

/// Of the displacement of a node compared with that of the lower one
fn sign(half: f64, node: usize, (_, opposite): Unknown) -> f64 {
    match (node, opposite) {
        (0, _) => 1.0,
        (_, false) => half,
        (_, true) => -half,
    }
}

impl<const B: usize> Sheet<B> {
    /// Each pair has `each` of the `unknowns`; the components left out are held at zero. `None` if the memory is not
    /// enough.
    pub fn new(layer: Arc<Layer>, graph: &Graph, each: usize, unknowns: Vec<Unknown>) -> Option<Self> {
        let count = layer.pairs.len();
        assert!(unknowns.len() == each * count);
        let even = Half::new(&layer, each, 1.0)?;
        let mut entries: Vec<Vec<Between>> = (0..even.fronts.count()).map(|_| vec![]).collect();
        let block = |i: u32, j: u32| (graph.half.find(i.min(j) as usize, i.max(j)) as u32, i <= j);
        for (p, nodes) in layer.pairs.iter().enumerate() {
            // A cell has both nodes of a pair or none.
            let around = graph.full.columns(nodes[0] as usize).iter();
            for (q, _) in around
                .map(|node| layer.pair[*node as usize])
                .filter(|(q, is_high)| *q as usize >= p && !is_high)
            {
                let others = layer.pairs[q as usize];
                let (front, at) = even.fronts.find([p, q as usize]);
                entries[front].push(Between {
                    pairs: [p as u32, q],
                    at,
                    blocks: NODES.map(|[a, b]| block(nodes[a], others[b])),
                });
            }
        }
        Some(Self {
            even,
            odd: None,
            with_odd: false,
            entries,
            own: layer.pairs.iter().map(|[low, _]| block(*low, *low).0).collect(),
            layer,
            unknowns,
            each,
            x: try_vec(0.0, each * count).ok()?,
        })
    }

    /// To be called when the matrix changes.
    pub fn forget(&mut self) {
        self.even.state = State::New;
        if let Some(odd) = &mut self.odd {
            odd.state = State::New;
        }
    }

    /// Makes [`Sheet::solve`] ready for loads like this one, or returns false if it cannot be used. `matrix` belongs to
    /// [`Graph::half`].
    pub fn prepare(&mut self, cx: &Context<'_>, matrix: &[[[f64; B]; B]], load: &[[f64; B]]) -> Result<bool, JobError> {
        self.factorize(cx, matrix, false)?;
        self.with_odd = self.even.state == State::Mixed || !self.is_even(load);
        if self.with_odd {
            if self.odd.is_none() {
                self.odd = Half::new(&self.layer, self.each, -1.0);
            }
            self.factorize(cx, matrix, true)?;
        }
        let ready = |half: &Half| matches!(half.state, State::Ready | State::Mixed);
        Ok(ready(&self.even) && (!self.with_odd || self.odd.as_ref().is_some_and(ready)))
    }

    fn is_even(&self, load: &[[f64; B]]) -> bool {
        let largest = load.as_flattened().iter().fold(0.0, |most: f64, f| most.max(f.abs()));
        let of_pairs = self.layer.pairs.iter().zip(self.unknowns.chunks_exact(self.each));
        of_pairs.into_iter().all(|([low, high], unknowns)| {
            unknowns.iter().all(|unknown| {
                let [low, high] = [low, high].map(|node| load[*node as usize][unknown.0]);
                (low - sign(1.0, 1, *unknown) * high).abs() <= SAME * largest
            })
        })
    }

    fn factorize(&mut self, cx: &Context<'_>, matrix: &[[[f64; B]; B]], odd: bool) -> Result<(), JobError> {
        let Self {
            even,
            odd: other,
            entries,
            own,
            unknowns,
            each,
            ..
        } = self;
        let Some(half) = (if odd { other.as_mut() } else { Some(even) }).filter(|half| half.state == State::New) else {
            return Ok(());
        };
        let d = *each;
        let of = |pair: u32| &unknowns[d * pair as usize..][..d];
        let size = |pair: u32| {
            let block = &matrix[own[pair as usize] as usize];
            of(pair).iter().fold(0.0, |most: f64, (c, _)| most.max(block[*c][*c]))
        };
        let differ = AtomicBool::new(false);
        let solved = half.fronts.factorize(cx, &|front, a| {
            let n = a.len().isqrt();
            for Between { pairs, at, blocks } in &entries[front] {
                let [rows, columns] = pairs.map(of);
                let most = SAME * size(pairs[0]).min(size(pairs[1]));
                for (r, row) in rows.iter().enumerate() {
                    for (c, column) in columns.iter().enumerate() {
                        let mut parts = [0.0; 4];
                        for ((part, (block, by_row)), [i, j]) in parts.iter_mut().zip(blocks).zip(NODES) {
                            let block = &matrix[*block as usize];
                            let entry = if *by_row {
                                block[column.0][row.0]
                            } else {
                                block[row.0][column.0]
                            };
                            *part = sign(half.sign, i, *row) * sign(half.sign, j, *column) * entry;
                        }
                        if (parts[0] - parts[1]).abs() > most || (parts[2] - parts[3]).abs() > most {
                            differ.store(true, Ordering::Relaxed);
                        }
                        let (i, j) = (d * at[0] as usize + r, d * at[1] as usize + c);
                        // Of a pair with itself both halves are here.
                        if at[0] != at[1] || i >= j {
                            a[i.max(j) * n + i.min(j)] += parts.iter().sum::<f64>() as f32;
                        }
                    }
                }
            }
            true
        })?;
        half.state = match (solved, differ.into_inner()) {
            (false, _) => State::Failed,
            (true, true) => State::Mixed,
            (true, false) => State::Ready,
        };
        Ok(())
    }

    /// Where the planes differ this is only close to the solution.
    pub fn solve(&mut self, pool: &Pool, b: &[[f32; B]], x: &mut [[f32; B]]) {
        let Self {
            layer,
            unknowns,
            each,
            x: both,
            ..
        } = self;
        change(pool, [&mut *x], |_, [x]| x.fill([0.0; B]));
        let of_pairs = || layer.pairs.iter().zip(unknowns.chunks_exact(*each)).enumerate();
        for half in [Some(&mut self.even), self.odd.as_mut().filter(|_| self.with_odd)]
            .into_iter()
            .flatten()
        {
            for (pair, ([low, high], unknowns)) in of_pairs() {
                for (to, unknown) in both[half.fronts.place(pair).expect(ALL)].iter_mut().zip(unknowns) {
                    let [low, high] = [low, high].map(|node| b[*node as usize][unknown.0]);
                    *to = low + sign(half.sign, 1, *unknown) as f32 * high;
                }
            }
            half.fronts.solve(pool, both);
            for (pair, ([low, high], unknowns)) in of_pairs() {
                for (value, unknown) in both[half.fronts.place(pair).expect(ALL)].iter().zip(unknowns) {
                    x[*low as usize][unknown.0] += *value;
                    x[*high as usize][unknown.0] += sign(half.sign, 1, *unknown) as f32 * value;
                }
            }
        }
    }
}

const ALL: &str = "every pair has a cell";
