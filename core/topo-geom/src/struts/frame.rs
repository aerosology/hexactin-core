//! Round bars that are rigidly joined: stress, buckling and how both change with every joint and diameter.
//!
//! Of a symmetric part only one share is computed, on the side of each plane with the positive coordinates. Everything that
//! the whole part can do is a sum of movements that each plane either keeps or reverses. Such a [`Kind`] of movement needs
//! only the share, with its own supports on the planes. A load belongs to one kind. Its forces then couple, in buckling, each kind
//! with the one that differs from it by the kind of the load.

use super::beam::{Bar, Beam, Ends, Local, axes, from_local, section, sum, to_local, work};
use super::dense::{Cholesky, Sparse, largest};
use super::space::Space;
use crate::vector::{Vec3, add, cross, dot as along, scale, sub};
use topo_core::math::{exp, ln, powi};

/// Beams in each bar
const PIECES: usize = 2;
/// Buckling shapes that limit a design, for each load and kind of movement
const MODES: usize = 3;
/// Limits further from being reached than this get no derivatives.
const NEAR: f64 = 0.8;

/// Which planes reverse a movement, one bit per axis
type Kind = usize;

/// Something rigid that struts end at: a support, or what a load acts on.
#[derive(Clone, Debug, PartialEq)]
pub struct Pad {
    pub center: Vec3,
    /// In which planes of symmetry its center lies
    pub on: [bool; 3],
    /// Displacement and rotation
    pub held: [bool; 6],
    /// The faces that it touches, by their number in [`Space::faces`]
    pub faces: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Load {
    /// Which planes reverse it
    pub kind: Kind,
    /// Whole force and moment at pads
    pub forces: Vec<(usize, Vec3, Vec3)>,
    /// Per volume
    pub body_force: Vec3,
}

/// In the share, seen from the point where the planes of symmetry meet.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    pub joints: Vec<Vec3>,
    /// The pad that a joint belongs to. It stays where it is.
    pub pads: Vec<Option<usize>>,
    pub bars: Vec<[usize; 2]>,
    pub diameters: Vec<f64>,
    /// Bars that the result of the optimization does not have
    pub added: Vec<bool>,
}

/// Same for all layouts of a part. `young` is 1 in the units of the computation.
pub struct Case {
    pub planes: [bool; 3],
    pub pads: Vec<Pad>,
    pub loads: Vec<Load>,
    pub poisson: f64,
    pub space: Space,
}

impl Case {
    /// The place in the computed share that stands for one in the whole part
    pub fn folded(&self, p: Vec3) -> Vec3 {
        [0, 1, 2].map(|d| if self.planes[d] { p[d].abs() } else { p[d] })
    }
}

pub struct Limits<'a> {
    /// Allowed stress of each bar
    pub stress: &'a [f64],
    /// Times a load may grow before something buckles
    pub buckling: f64,
    /// A length that makes the distance from the sides of the part comparable to the other limits
    pub unit: f64,
}

/// A limit that is kept is at least 0.
pub struct Values {
    pub volume: f64,
    pub limits: Vec<f64>,
    pub stress: f64,
    /// The least buckling factor of each load
    pub buckling: Vec<f64>,
}

pub struct Slopes {
    pub volume: Vec<f64>,
    /// Numbers of the limits that are close
    pub near: Vec<usize>,
    /// For each of these, by every variable
    pub limits: Vec<f64>,
}

/// Where the movement of a node comes from: a free node or a pad, and for a joint at a pad its place on it.
#[derive(Clone, Copy)]
struct Node {
    slot: usize,
    from_center: Option<Vec3>,
}

/// Of one kind of movement
struct Unknowns {
    kind: Kind,
    count: usize,
    /// The unknown that each movement of a slot is
    of_slot: Vec<Option<usize>>,
}

pub struct Frame<'a> {
    case: &'a Case,
    bars: Vec<[usize; 2]>,
    weights: Vec<f64>,
    /// Joints first, then those inside of the bars
    nodes: Vec<Node>,
    slots: usize,
    /// For each kind that there is
    unknowns: Vec<Unknowns>,
    /// The variable that each coordinate of a joint is
    free: Vec<[Option<usize>; 3]>,
    variables: usize,
    /// Numbers of the loads, without those that are the reverse of another one; true where the buckling of such a reverse counts as well
    loads: Vec<(usize, bool)>,
}

impl Load {
    fn is_reverse_of(&self, other: &Self) -> bool {
        let reversed = |a: &Vec3, b: &Vec3| (0..3).all(|d| a[d] == -b[d]);
        self.kind == other.kind
            && reversed(&self.body_force, &other.body_force)
            && self.forces.len() == other.forces.len()
            && self
                .forces
                .iter()
                .zip(&other.forces)
                .all(|(a, b)| a.0 == b.0 && reversed(&a.1, &b.1) && reversed(&a.2, &b.2))
    }
}

fn reverses(kind: Kind, axis: usize, movement: usize) -> bool {
    // A mirror turns the displacement along its normal and the rotations about the other axes.
    let turned = (movement % 3 == axis) == (movement < 3);
    (kind >> axis & 1 == 1) != turned
}

impl<'a> Frame<'a> {
    pub fn new(case: &'a Case, layout: &Layout) -> Self {
        let joints = layout.joints.len();
        let on = |p: Vec3| [0, 1, 2].map(|d| case.planes[d] && p[d] == 0.0);
        let in_plane = |[a, b]: [usize; 2]| {
            let (a, b) = (on(layout.joints[a]), on(layout.joints[b]));
            [0, 1, 2].map(|d| a[d] && b[d])
        };
        let count = |on: [bool; 3]| on.iter().filter(|x| **x).count() as u32;
        let pads = case.pads.len();
        let mut slots = pads;
        let mut where_on: Vec<[bool; 3]> = case.pads.iter().map(|p| p.on).collect();
        let mut nodes = vec![];
        for (p, pad) in layout.joints.iter().zip(&layout.pads) {
            nodes.push(match pad {
                Some(pad) => Node {
                    slot: *pad,
                    from_center: Some(sub(*p, case.pads[*pad].center)),
                },
                None => {
                    where_on.push(on(*p));
                    slots += 1;
                    Node {
                        slot: slots - 1,
                        from_center: None,
                    }
                }
            });
        }
        for bar in &layout.bars {
            for _ in 1..PIECES {
                nodes.push(Node {
                    slot: slots,
                    from_center: None,
                });
                where_on.push(in_plane(*bar));
                slots += 1;
            }
        }
        let mut variables = 0;
        let free = (0..joints).map(|j| {
            [0, 1, 2].map(|d| {
                let moves = layout.pads[j].is_none() && !on(layout.joints[j])[d];
                moves.then(|| {
                    variables += 1;
                    variables - 1
                })
            })
        });
        let free = free.collect();
        let mut frame = Self {
            case,
            bars: layout.bars.clone(),
            weights: layout.bars.iter().map(|b| powi(0.5, count(in_plane(*b)))).collect(),
            nodes,
            slots,
            unknowns: vec![],
            free,
            variables: variables + layout.bars.len(),
            loads: vec![],
        };
        for (n, load) in case.loads.iter().enumerate() {
            match frame
                .loads
                .iter_mut()
                .find(|(other, _)| load.is_reverse_of(&case.loads[*other]))
            {
                // What a mirror reverses buckles the same in both directions.
                Some((_, both)) => *both = load.kind == 0,
                None => frame.loads.push((n, false)),
            }
        }
        let order = frame.order();
        for kind in (0..8).filter(|kind| (0..3).all(|d| case.planes[d] || kind >> d & 1 == 0)) {
            let (mut all, mut n) = (vec![None; 6 * slots], 0);
            for slot in &order {
                for m in 0..6 {
                    let held = case.pads.get(*slot).is_some_and(|pad| pad.held[m]);
                    if !held && (0..3).all(|d| !where_on[*slot][d] || !reverses(kind, d, m)) {
                        all[6 * slot + m] = Some(n);
                        n += 1;
                    }
                }
            }
            frame.unknowns.push(Unknowns {
                kind,
                count: n,
                of_slot: all,
            });
        }
        frame
    }

    /// Of the slots that bars reach, so that neighbors have close numbers.
    fn order(&self) -> Vec<usize> {
        let mut next = vec![vec![]; self.slots];
        for bar in 0..self.bars.len() {
            for piece in 0..PIECES {
                let [a, b] = self.ends(bar, piece).map(|n| self.nodes[n].slot);
                next[a].push(b);
                next[b].push(a);
            }
        }
        let mut order: Vec<usize> = vec![];
        let mut known = vec![false; self.slots];
        while let Some(start) = (0..self.slots)
            .filter(|s| !known[*s] && !next[*s].is_empty())
            .min_by_key(|s| next[*s].len())
        {
            known[start] = true;
            let mut at = order.len();
            order.push(start);
            while at < order.len() {
                let mut new: Vec<usize> = next[order[at]].iter().copied().filter(|s| !known[*s]).collect();
                new.sort_unstable_by_key(|s| (next[*s].len(), *s));
                for s in new {
                    if !std::mem::replace(&mut known[s], true) {
                        order.push(s);
                    }
                }
                at += 1;
            }
        }
        order.reverse();
        order
    }

    pub fn variables(&self) -> usize {
        self.variables
    }

    pub fn free(&self) -> &[[Option<usize>; 3]] {
        &self.free
    }

    fn ends(&self, bar: usize, piece: usize) -> [usize; 2] {
        let inner = |k: usize| self.free.len() + bar * (PIECES - 1) + k - 1;
        let [a, b] = self.bars[bar];
        [
            if piece == 0 { a } else { inner(piece) },
            if piece + 1 == PIECES { b } else { inner(piece + 1) },
        ]
    }

    /// Movement of both ends of a beam, from that of all unknowns of a kind
    fn gather(&self, unknowns: &[Option<usize>], u: &[f64], [a, b]: [usize; 2]) -> Ends {
        let one = |n: usize| {
            let Node { slot, from_center } = self.nodes[n];
            let [moved, turned] = [0, 3].map(|m| [0, 1, 2].map(|d| unknowns[6 * slot + m + d].map_or(0.0, |i| u[i])));
            [from_center.map_or(moved, |r| add(moved, cross(turned, r))), turned]
        };
        let ([a, b], [c, d]) = (one(a), one(b));
        [a, b, c, d]
    }

    /// The other way round for forces
    fn scatter(&self, unknowns: &[Option<usize>], f: &Ends, [a, b]: [usize; 2], factor: f64, to: &mut [f64]) {
        for (n, force, moment) in [(a, f[0], f[1]), (b, f[2], f[3])] {
            let Node { slot, from_center } = self.nodes[n];
            let moment = from_center.map_or(moment, |r| add(moment, cross(r, force)));
            for d in 0..3 {
                for (m, value) in [(d, force[d]), (3 + d, moment[d])] {
                    if let Some(i) = unknowns[6 * slot + m] {
                        to[i] += factor * value;
                    }
                }
            }
        }
    }

    fn beams(&self) -> impl Iterator<Item = (usize, [usize; 2])> {
        (0..self.bars.len()).flat_map(move |bar| (0..PIECES).map(move |piece| (bar, self.ends(bar, piece))))
    }

    /// A matrix with a row for each unknown of `to` and a column for each of `from`, where `apply` gives the forces at the ends of a beam.
    fn assemble(&self, to: &Unknowns, from: &Unknowns, apply: impl Fn(usize, usize, &Ends) -> Ends) -> Vec<f64> {
        let mut all = vec![0.0; to.count * from.count];
        let (mut moved, mut forces) = (vec![0.0; from.count], vec![0.0; to.count]);
        for (i, (b, ends)) in self.beams().enumerate() {
            let touched = |of: &Unknowns| {
                let slots = ends.map(|n| self.nodes[n].slot);
                let count = if slots[0] == slots[1] { 1 } else { 2 };
                let all = slots[..count]
                    .iter()
                    .flat_map(|slot| of.of_slot[6 * slot..][..6].iter().flatten().copied());
                all.collect::<Vec<usize>>()
            };
            let rows = touched(to);
            for j in touched(from) {
                moved[j] = 1.0;
                let f = apply(i, b, &self.gather(&from.of_slot, &moved, ends));
                moved[j] = 0.0;
                self.scatter(&to.of_slot, &f, ends, 1.0, &mut forces);
                for i in &rows {
                    all[i * from.count + j] += std::mem::take(&mut forces[*i]);
                }
            }
        }
        all
    }

    fn factor(&self, bars: &[Bar], of: &Unknowns) -> Option<Cholesky> {
        let stiff = |_, b: usize, u: &Ends| {
            let Bar { axes, beam, weight, .. } = &bars[b];
            from_local(axes, &beam.apply(&to_local(axes, u)).map(|f| f * weight))
        };
        Cholesky::new(self.assemble(of, of, stiff), of.count)
    }

    /// `None` if nothing holds the frame.
    pub fn evaluate(
        &self,
        joints: &[Vec3],
        diameters: &[f64],
        limits: &Limits<'_>,
        slopes: bool,
    ) -> Option<(Values, Option<Slopes>)> {
        let case = self.case;
        let count = self.bars.len();
        let bars: Vec<Bar> = (0..count)
            .map(|b| {
                let [from, to] = self.bars[b].map(|j| joints[j]);
                let (axes, long) = axes(scale(sub(to, from), 1.0 / PIECES as f64));
                let d = diameters[b];
                Bar {
                    axes,
                    long,
                    beam: Beam::stiffness(long, d, case.poisson),
                    d,
                    weight: self.weights[b],
                }
            })
            .collect();
        if !bars.iter().all(|b| b.long > 0.0 && b.long.is_finite() && b.d > 0.0) {
            return None;
        }
        let factors: Vec<Cholesky> = self
            .unknowns
            .iter()
            .map(|of| self.factor(&bars, of))
            .collect::<Option<_>>()?;
        let of_kind = |kind: Kind| self.unknowns.iter().position(|of| of.kind == kind);
        let copies = powi(2.0, case.planes.iter().filter(|p| **p).count() as u32);
        let beam_volume = |b: &Bar| section(b.d).0 * b.long * b.weight;
        let volume = copies * PIECES as f64 * bars.iter().map(beam_volume).sum::<f64>();

        let mut values = Values {
            volume,
            limits: vec![],
            stress: 0.0,
            buckling: vec![],
        };
        let mut all = slopes.then(|| {
            let mut by = vec![0.0; self.variables];
            for (b, bar) in bars.iter().enumerate() {
                let whole = copies * PIECES as f64 * bar.weight;
                let (area, _) = section(bar.d);
                self.add_by(
                    b,
                    scale(bar.axes[0], whole * area / PIECES as f64),
                    whole * bar.long * 2.0 * area / bar.d,
                    &mut by,
                );
            }
            Slopes {
                volume: by,
                near: vec![],
                limits: vec![],
            }
        });

        for (load, both) in &self.loads {
            let load = &case.loads[*load];
            let at = of_kind(load.kind)?;
            let Unknowns {
                count: n,
                of_slot: unknowns,
                ..
            } = &self.unknowns[at];
            let mut u = vec![0.0; *n];
            for (pad, force, moment) in &load.forces {
                let on = case.pads[*pad].on.iter().filter(|x| **x).count() as u32;
                for d in 0..3 {
                    for (m, value) in [(d, force[d]), (3 + d, moment[d])] {
                        if let Some(i) = unknowns[6 * pad + m] {
                            u[i] += value * powi(0.5, on);
                        }
                    }
                }
            }
            for (b, ends) in self.beams() {
                let half = scale(load.body_force, 0.5 * beam_volume(&bars[b]));
                self.scatter(unknowns, &[half, [0.0; 3], half, [0.0; 3]], ends, 1.0, &mut u);
            }
            factors[at].solve(&mut u);
            let moved: Vec<Ends> = self.beams().map(|(_, ends)| self.gather(unknowns, &u, ends)).collect();
            let forces: Vec<Local> = self
                .beams()
                .zip(&moved)
                .map(|((b, _), u)| bars[b].beam.apply(&to_local(&bars[b].axes, u)))
                .collect();

            // How the movement changes with every variable
            let changes: Option<Vec<Vec<f64>>> = slopes.then(|| {
                let mut all = vec![vec![0.0; *n]; self.variables];
                for (i, (b, ends)) in self.beams().enumerate() {
                    let bar = &bars[b];
                    let (area, _) = section(bar.d);
                    let weigh = |f: Ends, volume: f64| {
                        let half = scale(load.body_force, 0.5 * volume);
                        sum(&f.map(|f| scale(f, -1.0)), 1.0, &[half, [0.0; 3], half, [0.0; 3]])
                    };
                    let by_length = bar.beam.by_length(bar.long);
                    for d in 0..3 {
                        let mut by = [0.0; 3];
                        by[d] = 1.0 / PIECES as f64;
                        let f = weigh(
                            bar.turned(&bar.beam, &by_length, &moved[i], by),
                            area * along(bar.axes[0], by),
                        );
                        for (end, sign) in [(0, -1.0), (1, 1.0)] {
                            if let Some(x) = self.free[self.bars[b][end]][d] {
                                self.scatter(unknowns, &f, ends, sign * bar.weight, &mut all[x]);
                            }
                        }
                    }
                    let thicker = bar.beam.by_diameter(bar.d).apply(&to_local(&bar.axes, &moved[i]));
                    let f = weigh(from_local(&bar.axes, &thicker), 2.0 * area / bar.d * bar.long);
                    self.scatter(unknowns, &f, ends, bar.weight, &mut all[self.variables - count + b]);
                }
                all.iter_mut().for_each(|x| factors[at].solve(x));
                all
            });
            // Of a beam, in its own axes
            let force_change = |i: usize, b: usize, ends: [usize; 2], of: &dyn Fn(&Local) -> f64, to: &mut Vec<f64>| {
                let bar = &bars[b];
                let changes = changes.as_ref().map_or(&[][..], Vec::as_slice);
                to.extend(changes.iter().map(|du| {
                    let du = self.gather(unknowns, du, ends);
                    of(&bar.beam.apply(&to_local(&bar.axes, &du)))
                }));
                let by_length = bar.beam.by_length(bar.long).apply(&to_local(&bar.axes, &moved[i]));
                let own = [0, 1, 2].map(|d| {
                    let mut by = [0.0; 3];
                    by[d] = 1.0 / PIECES as f64;
                    let turn = scale(cross(bar.axes[0], by), 1.0 / bar.long);
                    let back = bar.beam.apply(&to_local(&bar.axes, &moved[i].map(|u| cross(turn, u))));
                    of(&by_length) * along(bar.axes[0], by) - of(&back)
                });
                let thicker = bar.beam.by_diameter(bar.d).apply(&to_local(&bar.axes, &moved[i]));
                let from = to.len() - self.variables;
                self.add_by(b, own, of(&thicker), &mut to[from..]);
            };

            // Buckling
            let pull: Vec<f64> = forces.iter().map(|f| f[6]).collect();
            let mut pull_changes: Option<Vec<f64>> = None;
            let mut worst = 0.0f64;
            let directions = if *both { &[1.0, -1.0][..] } else { &[1.0] };
            for (one, first, direction) in directions
                .iter()
                .flat_map(|d| self.unknowns.iter().enumerate().map(move |(n, of)| (n, of, *d)))
            {
                let Unknowns {
                    kind,
                    count: n1,
                    of_slot: unknowns1,
                } = first;
                let Some(two) = of_kind(kind ^ load.kind).filter(|two| *two >= one) else {
                    continue;
                };
                let second = &self.unknowns[two];
                let Unknowns {
                    count: n2,
                    of_slot: unknowns2,
                    ..
                } = second;
                let apart = two != one;
                let size = if apart { n1 + n2 } else { *n1 };
                if *n1 == 0 || *n2 == 0 {
                    continue;
                }
                let pushes = |i: usize, b: usize, u: &Ends| {
                    let bar = &bars[b];
                    let f = Beam::pulled(bar.long).apply(&to_local(&bar.axes, u));
                    from_local(&bar.axes, &f.map(|f| -direction * pull[i] * bar.weight * f))
                };
                let push = { Sparse::new(&self.assemble(second, first, pushes), *n1) };
                let pushed = |v: &[f64]| {
                    let mut to = vec![0.0; size];
                    let mut v1 = v[..*n1].to_vec();
                    factors[one].backward(&mut v1);
                    push.add(&v1, &mut to[size - n2..]);
                    factors[two].forward(&mut to[size - n2..]);
                    if apart {
                        let mut v2 = v[*n1..].to_vec();
                        factors[two].backward(&mut v2);
                        push.add_turned(&v2, &mut to[..*n1]);
                        factors[one].forward(&mut to[..*n1]);
                    }
                    to
                };
                for (mu, mode) in largest(size, MODES, exp(-NEAR) / limits.buckling, pushed) {
                    worst = worst.max(mu);
                    let limit = -ln((mu * limits.buckling).max(1e-9));
                    values.limits.push(limit);
                    let Some(all) = all.as_mut().filter(|_| limit < NEAR) else {
                        continue;
                    };
                    let pull_changes = pull_changes.get_or_insert_with(|| {
                        let mut all = vec![];
                        for (i, (b, ends)) in self.beams().enumerate() {
                            force_change(i, b, ends, &|f| f[6], &mut all);
                        }
                        all
                    });
                    let (mut v1, mut v2) = (mode[..*n1].to_vec(), mode[size - n2..].to_vec());
                    factors[one].backward(&mut v1);
                    factors[two].backward(&mut v2);
                    let twice = if apart { 2.0 } else { 1.0 };
                    let mut by = vec![0.0; self.variables];
                    for (i, (b, ends)) in self.beams().enumerate() {
                        let bar = &bars[b];
                        let (u1, u2) = (self.gather(unknowns1, &v1, ends), self.gather(unknowns2, &v2, ends));
                        let (pulled, longer) = (Beam::pulled(bar.long), Beam::pulled_by_length(bar.long));
                        let by_length = bar.beam.by_length(bar.long);
                        let bent = |f: &dyn Fn(&Ends) -> Ends| {
                            work(&u1, &f(&u1)) + if apart { work(&u2, &f(&u2)) } else { 0.0 }
                        };
                        let own = [0, 1, 2].map(|d| {
                            let mut v = [0.0; 3];
                            v[d] = 1.0 / PIECES as f64;
                            let less = direction * pull[i] * work(&u1, &bar.turned(&pulled, &longer, &u2, v));
                            -bar.weight * (twice * less + mu * bent(&|u| bar.turned(&bar.beam, &by_length, u, v)))
                        });
                        let thicker = bar.beam.by_diameter(bar.d);
                        let stiffer = bent(&|u| from_local(&bar.axes, &thicker.apply(&to_local(&bar.axes, u))));
                        self.add_by(b, own, -bar.weight * mu * stiffer, &mut by);
                        let held = work(&u1, &from_local(&bar.axes, &pulled.apply(&to_local(&bar.axes, &u2))));
                        let pulls = &pull_changes[i * self.variables..][..self.variables];
                        by.iter_mut()
                            .zip(pulls)
                            .for_each(|(x, n)| *x -= bar.weight * direction * twice * held * n);
                    }
                    all.near.push(values.limits.len() - 1);
                    all.limits.extend(by.iter().map(|x| -x / mu));
                }
            }
            values.buckling.push(1.0 / worst.max(f64::MIN_POSITIVE));

            // Stress at the ends of all beams
            for (i, (b, ends)) in self.beams().enumerate() {
                let bar = &bars[b];
                let (area, inertia) = section(bar.d);
                for end in [0, 6] {
                    let f = &forces[i];
                    let (pull, bend) = (f[end], (f[end + 4] * f[end + 4] + f[end + 5] * f[end + 5]).sqrt());
                    let (r, twist) = (bar.d / (2.0 * inertia), f[end + 3]);
                    let (normal, shear) = (pull.abs() / area + bend * r, twist * r / 2.0);
                    let stress = (normal * normal + 3.0 * shear * shear).sqrt();
                    values.stress = values.stress.max(stress);
                    let limit = 1.0 - stress / limits.stress[b];
                    values.limits.push(limit);
                    let Some(all) = all.as_mut().filter(|_| limit < NEAR) else {
                        continue;
                    };
                    let (by_normal, by_shear) = (normal / stress, 3.0 * shear / stress);
                    let per_bend = if bend > 0.0 { by_normal * r / bend } else { 0.0 };
                    let of = |df: &Local| {
                        by_normal * pull.signum() * df[end] / area
                            + per_bend * (f[end + 4] * df[end + 4] + f[end + 5] * df[end + 5])
                            + by_shear * r / 2.0 * df[end + 3]
                    };
                    let from = all.limits.len();
                    force_change(i, b, ends, &of, &mut all.limits);
                    let thinner = by_normal * (2.0 * pull.abs() / area + 3.0 * bend * r) + by_shear * 3.0 * shear;
                    all.limits[from + self.variables - count + b] -= thinner / bar.d;
                    all.limits[from..].iter_mut().for_each(|x| *x /= -limits.stress[b]);
                    all.near.push(values.limits.len() - 1);
                }
            }
        }

        for (b, bar) in self.bars.iter().enumerate() {
            let [from, to] = bar.map(|j| joints[j]);
            let pads = bar.map(|j| (j < joints.len()).then(|| self.pad_of(j)).flatten());
            let (room, [by_from, by_to]) = case.space.around(from, to, pads, diameters[b]);
            let limit = (room - 0.5 * diameters[b]) / limits.unit;
            values.limits.push(limit);
            let Some(all) = all.as_mut().filter(|_| limit < NEAR) else {
                continue;
            };
            let mut by = vec![0.0; self.variables];
            for (j, slope) in bar.iter().zip([by_from, by_to]) {
                for d in 0..3 {
                    if let Some(x) = self.free[*j][d] {
                        by[x] += slope[d] / limits.unit;
                    }
                }
            }
            by[self.variables - count + b] -= 0.5 / limits.unit;
            all.near.push(values.limits.len() - 1);
            all.limits.extend(by);
        }
        Some((values, all))
    }

    fn pad_of(&self, joint: usize) -> Option<usize> {
        let Node { slot, from_center } = self.nodes[joint];
        from_center.map(|_| slot)
    }

    /// Adds what changes with the vector along a bar and with its diameter.
    fn add_by(&self, bar: usize, by_vector: Vec3, by_diameter: f64, to: &mut [f64]) {
        for (end, sign) in [(0, -1.0), (1, 1.0)] {
            for d in 0..3 {
                if let Some(x) = self.free[self.bars[bar][end]][d] {
                    to[x] += sign * by_vector[d];
                }
            }
        }
        to[self.variables - self.bars.len() + bar] += by_diameter;
    }

    /// The displacement of the joints under a load, for tests and pictures.
    #[cfg(test)]
    pub fn displacement(&self, joints: &[Vec3], diameters: &[f64], load: usize) -> Vec<Vec3> {
        let bars: Vec<Bar> = (0..self.bars.len())
            .map(|b| {
                let [from, to] = self.bars[b].map(|j| joints[j]);
                let (axes, long) = axes(scale(sub(to, from), 1.0 / PIECES as f64));
                let beam = Beam::stiffness(long, diameters[b], self.case.poisson);
                Bar {
                    axes,
                    long,
                    beam,
                    d: diameters[b],
                    weight: self.weights[b],
                }
            })
            .collect();
        let of = self
            .unknowns
            .iter()
            .find(|of| of.kind == self.case.loads[load].kind)
            .unwrap();
        let mut u = vec![0.0; of.count];
        for (pad, force, moment) in &self.case.loads[load].forces {
            let on = self.case.pads[*pad].on.iter().filter(|x| **x).count() as u32;
            for (m, value) in force.iter().chain(moment).enumerate() {
                if let Some(i) = of.of_slot[6 * pad + m] {
                    u[i] += value * powi(0.5, on);
                }
            }
        }
        self.factor(&bars, of).unwrap().solve(&mut u);
        (0..joints.len())
            .map(|j| self.gather(&of.of_slot, &u, [j, j])[0])
            .collect()
    }
}
