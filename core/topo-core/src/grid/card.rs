//! Hands the solver for cubes to a graphics card, which gets every grid as a full box.

use super::elasticity::Density;
use super::layout::{EIGHT, Field, Layout, NOWHERE};
use super::multigrid::{Held, Rows, field};
use super::stencil::STENCIL;
use crate::accelerator::{Accelerator, Answer, Grid, System, Weights};
use crate::discretization::{number, place};
use crate::gradients::Gradients;
use crate::job::{Context, JobError, room_for, try_vec};
use crate::vector::{change, convert, slices, slices_mut, to_single};
use std::borrow::Cow;

/// The places of each block of nodes in both.
fn blocks<'a>(layout: &'a Layout, whole: &'a Layout) -> impl Iterator<Item = (usize, usize)> + 'a {
    (0..layout.rows()).flat_map(move |w| {
        let first = whole.first_place(w);
        layout.node_blocks(w).map(move |(i, place)| (place, first + i))
    })
}

/// For several values per node, one array after the other.
fn on_whole_nodes<'a>(layout: &Layout, whole: &Layout, values: &'a [f32]) -> Result<Cow<'a, [f32]>, JobError> {
    if layout.is_full() {
        return Ok(Cow::Borrowed(values));
    }
    let mut to = try_vec(0.0, values.len() / layout.len * whole.len)?;
    for (from, to) in values.chunks_exact(layout.len).zip(to.chunks_exact_mut(whole.len)) {
        blocks(layout, whole).for_each(|(a, b)| to[b..b + EIGHT].copy_from_slice(&from[a..a + EIGHT]));
    }
    Ok(Cow::Owned(to))
}

/// For [`STENCIL`] rows per row of nodes.
fn on_whole_rows<'a>(layout: &Layout, whole: &Layout, values: &'a [f32]) -> Result<Cow<'a, [f32]>, JobError> {
    if layout.is_full() || values.is_empty() {
        return Ok(Cow::Borrowed(values));
    }
    let long = whole.longest_row();
    let mut to = try_vec(0.0, STENCIL * long * whole.rows())?;
    for (w, to) in to.chunks_exact_mut(STENCIL * long).enumerate() {
        let own = layout.node_row(w);
        let (before, row) = (EIGHT * own.start, EIGHT * own.len());
        for (i, place) in layout.node_blocks(w) {
            let at = place - layout.first_place(w);
            for entry in 0..STENCIL {
                let from = &values[STENCIL * before + entry * row + at..][..EIGHT];
                to[entry * long + i..][..EIGHT].copy_from_slice(from);
            }
        }
    }
    Ok(Cow::Owned(to))
}

/// For eight rows per row of cells.
fn on_whole_cells<'a>(layout: &Layout, whole: &Layout, values: &'a [f32]) -> Result<Cow<'a, [f32]>, JobError> {
    if layout.is_full() || values.is_empty() {
        return Ok(Cow::Borrowed(values));
    }
    let [_, ny, nz] = layout.cells;
    let mut to = try_vec(0.0, 8 * whole.cell_len)?;
    for w in 0..ny * nz {
        let (j, k) = (w % ny, w / ny);
        for from in layout.beams(j, k, EIGHT) {
            let Some(at) = whole.beam(from.i, j, k) else { continue };
            for q in 0..8 {
                let values = &values[from.eighth + q * from.row..][..EIGHT];
                to[at.eighth + q * at.row..][..EIGHT].copy_from_slice(values);
            }
        }
    }
    Ok(Cow::Owned(to))
}

pub struct Accelerated {
    pub device: Box<dyn Accelerator>,
    /// It has the current system.
    pub ready: bool,
    /// The card knows only full boxes.
    whole: Layout,
    /// The residual and the answer in `whole`; empty if the grid is a full box itself.
    on_card: [Field<f32>; 2],
    fixed: Vec<u32>,
    /// As in [`System`].
    sprung: Vec<u32>,
    springs: Vec<f32>,
    x: Field<f32>,
}

/// The cell and the corner in it that stand for the node at a place: any of the cells around it would do.
fn cell_at(layout: &Layout, place: usize) -> (usize, usize) {
    let at = layout.position(place);
    let cell: [usize; 3] = std::array::from_fn(|d| at[d].min(layout.cells[d] - 1));
    let corner = (0..3).map(|d| (at[d] - cell[d]) << d).sum();
    (number(layout.cells, cell), corner)
}

/// Each answer of the graphics card makes the residual this much smaller: less costs more rounds, and more is close to
/// what single precision can do.
const REDUCTION: f64 = 1e-4;
/// For an answer that needs to be only about right: more steps on the card cost less than what goes on around them.
const AT_ONCE: f64 = 0.1;
/// Three are usual.
const ROUNDS: usize = 12;

impl Accelerated {
    /// `held` is what is held now and, after it, under other loads.
    pub fn new(device: Box<dyn Accelerator>, layout: &Layout, held: &[&Held<f64>]) -> Result<Self, JobError> {
        let of_nodes = held.iter().flat_map(|held| held.springs.iter().flatten());
        // The faces are the same under all loads.
        let of_faces = held[0].faces.iter().map(|face| number(layout.cells, face.cell));
        let mut sprung = room_for(of_faces.len() + of_nodes.clone().count())?;
        sprung.extend(of_faces.map(|cell| cell as u32));
        sprung.extend(of_nodes.map(|(place, _)| cell_at(layout, *place as usize).0 as u32));
        sprung.sort_unstable();
        sprung.dedup();
        let whole = Layout::new(layout.cells)?;
        let on_card = if layout.is_full() {
            Default::default()
        } else {
            [field(0.0, whole.len)?, field(0.0, whole.len)?]
        };
        let mut own = Self {
            device,
            ready: false,
            fixed: try_vec(0, whole.len)?,
            whole,
            on_card,
            springs: try_vec(0.0, 192 * sprung.len())?,
            sprung,
            x: field(0.0, layout.len)?,
        };
        own.hold(layout, held[0]);
        Ok(own)
    }

    pub fn hold(&mut self, layout: &Layout, held: &Held<f64>) {
        let Self { whole, fixed, .. } = self;
        // What has no place has no cell either, and counts as fixed.
        let count = whole.cells.map(|c| c + 1);
        for (node, place_in_whole) in whole.nodes() {
            let [i, j, k] = place(count, node);
            fixed[place_in_whole] = if layout.node(i, j, k) == NOWHERE { 7 } else { 0 };
        }
        for (c, nodes) in held.fixed.iter().enumerate() {
            for node in nodes {
                let [i, j, k] = layout.position(*node as usize);
                fixed[whole.node(i, j, k)] |= 1 << c;
            }
        }
    }

    /// Hands over the system for the present density. Without the memory for it, or if the card refuses, `ready` is false.
    pub fn set(
        &mut self,
        layout: &Layout,
        held: &Held<f64>,
        (size, poisson, epsilon): ([f64; 3], f64, f64),
        density: &Density<f32>,
        rows: &[Rows<'_>],
        direct: &[f32],
    ) {
        self.set_springs(layout, held);
        let all = || -> Result<_, JobError> {
            let grids = rows.iter().map(|rows| {
                let whole = Layout::new(rows.layout.cells)?;
                let matrix = on_whole_rows(rows.layout, &whole, rows.matrix)?;
                let inverse = on_whole_nodes(rows.layout, &whole, rows.inverse)?;
                Ok((whole, matrix, inverse))
            });
            let grids = grids.collect::<Result<Vec<_>, JobError>>()?;
            let density_there = on_whole_nodes(layout, &self.whole, &density.nodal)?;
            let weights = if density.stored.is_empty() {
                &density.inside[..]
            } else {
                &density.stored
            };
            Ok((grids, density_there, on_whole_cells(layout, &self.whole, weights)?))
        };
        let Ok((grids, density_there, weights)) = all() else {
            self.ready = false;
            return;
        };
        self.ready = self.device.set(&System {
            size,
            poisson,
            epsilon,
            density: &density_there,
            weights: match (density.stored.is_empty(), density.inside.is_empty()) {
                (false, _) => Weights::Stiffness(&weights),
                (true, false) => Weights::Shares(&weights),
                (true, true) => Weights::None,
            },
            sprung: &self.sprung,
            springs: &self.springs,
            fixed: &self.fixed,
            grids: grids
                .iter()
                .zip(rows)
                .map(|((whole, matrix, inverse), rows)| Grid {
                    cells: whole.cells,
                    row: whole.longest_row(),
                    len: whole.len,
                    halved: rows.halved,
                    twice: rows.twice,
                    matrix,
                    inverse,
                    steps: rows.steps,
                })
                .collect(),
            direct,
        });
    }

    /// The preconditioned answer of the card for `r`, in `self.x`
    fn ask(&mut self, layout: &Layout, r: &Field<f32>, goal: f64, reduction: f64) -> Option<Answer> {
        if layout.is_full() {
            return self.device.solve(r, &mut self.x, goal, reduction);
        }
        let Self { whole, on_card, x, .. } = self;
        let [there, answer] = on_card;
        for (from, to) in r.iter().zip(&mut *there) {
            blocks(layout, whole).for_each(|(a, b)| to[b..b + EIGHT].copy_from_slice(&from[a..a + EIGHT]));
        }
        let found = self.device.solve(there, answer, goal, reduction)?;
        for (from, to) in answer.iter().zip(x) {
            blocks(layout, whole).for_each(|(a, b)| to[a..a + EIGHT].copy_from_slice(&from[b..b + EIGHT]));
        }
        Some(found)
    }

    /// Fills in [`System::springs`] for the present stiffness of the faces.
    fn set_springs(&mut self, layout: &Layout, held: &Held<f64>) {
        let Self { sprung, springs, .. } = self;
        springs.fill(0.0);
        // Every cell asked for is in the list.
        let first = |cell: usize| 192 * sprung.binary_search(&(cell as u32)).unwrap_or_default();
        for face in &held.faces {
            let to = &mut springs[first(number(layout.cells, face.cell))..][..192];
            for (c, stiffness) in face.stiffness.iter().enumerate() {
                for (j, row) in face.shape.iter().enumerate() {
                    for (i, share) in row.iter().enumerate() {
                        to[64 * c + 8 * i + j] += (stiffness * share) as f32;
                    }
                }
            }
        }
        for (c, nodes) in held.springs.iter().enumerate() {
            for (place, stiffness) in nodes {
                let (cell, corner) = cell_at(layout, *place as usize);
                springs[first(cell) + 64 * c + 9 * corner] += *stiffness as f32;
            }
        }
    }

    /// Improves `gradients.x`, once `gradients.r` is set. Returns the number of iterations, or `None` if the graphics card
    /// does not get there; `x` is then still a start vector, and `r` belongs to it. With a `tolerance` of 1, `x` is what the graphics card makes of
    /// `b` at once, and `r` is not needed.
    pub fn solve(
        &mut self,
        cx: &Context<'_>,
        layout: &Layout,
        tolerance: f64,
        gradients: &mut Gradients<3>,
        r32: &mut Field<f32>,
        residual: impl Fn(&Field<f64>, &Field<f64>, &mut Field<f64>),
    ) -> Result<Option<usize>, JobError> {
        let (pool, Gradients { b, x, r, .. }) = (cx.pool, gradients);
        let size = to_single(pool, slices(b), slices_mut(r32));
        if tolerance >= 1.0 {
            return Ok(self.ask(layout, r32, 0.0, AT_ONCE).map(|answer| {
                convert(pool, slices(&self.x), slices_mut(x), |step| f64::from(step) * size);
                answer.iterations
            }));
        }
        let Some(whole) = self.ask(layout, r32, f64::INFINITY, 1.0) else {
            return Ok(None);
        };
        let goal = tolerance * whole.length * size;
        let (mut iterations, mut before) = (0, f64::INFINITY);
        for _ in 0..ROUNDS {
            cx.check_cancelled()?;
            let size = to_single(pool, slices(r), slices_mut(r32));
            let Some(answer) = self.ask(layout, r32, goal / size, REDUCTION) else {
                break;
            };
            let length = answer.length * size;
            if length <= goal {
                return Ok(Some(iterations));
            }
            let closer = length < 0.5 * before;
            if !closer || answer.iterations == 0 {
                break;
            }
            (iterations, before) = (iterations + answer.iterations, length);
            change(pool, slices_mut(x), |piece, x| {
                for (x, step) in x.into_iter().zip(&self.x) {
                    let step = &step[piece.clone()];
                    x.iter_mut()
                        .zip(step)
                        .for_each(|(x, step)| *x += f64::from(*step) * size);
                }
            });
            residual(b, x, r);
        }
        Ok(None)
    }
}
