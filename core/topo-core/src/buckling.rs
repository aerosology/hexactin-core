//! How many times its load a finished part in a grid of cubes carries before its slender struts buckle, and how it moves then.

use crate::discretization::Grid;
use crate::eigen::{Found, Part, Search, smooth_of_all_kinds};
use crate::grid::stress_forces::{StressForces, with_material};
use crate::job::{Context, JobError, try_collect, try_vec};
use crate::opt::{Optimization, Rough};
use crate::problem::Material;
use crate::symmetry::{Loads, Mirrored};
use crate::vector::change;

/// A force below this share of the largest is left over from rounding.
const ROUNDING: f64 = 1e-6;
/// Of a movement, relative to its value
const EXACT: f64 = 0.01;
const NONE: u32 = u32::MAX;

/// Of the nodes of a grid those at the part, of which the movements are
struct AtPart {
    /// Their numbers in the grid
    nodes: Vec<u32>,
    /// For each node of the grid its number among them, or [`NONE`]
    own: Vec<u32>,
}

impl AtPart {
    fn new(nodes: Vec<u32>, count: usize) -> Result<Self, JobError> {
        let mut own = try_vec(NONE, count)?;
        (0u32..).zip(&nodes).for_each(|(n, node)| own[*node as usize] = n);
        Ok(Self { nodes, own })
    }

    /// Three values for each of these nodes, from those of all
    fn of_part(&self, cx: &Context<'_>, all: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut own = try_vec(0.0, 3 * self.nodes.len())?;
        let all = all.as_chunks::<3>().0;
        change(cx.pool, [own.as_chunks_mut::<3>().0], |piece, [to]| {
            to.iter_mut()
                .zip(&self.nodes[piece])
                .for_each(|(to, node)| *to = all[*node as usize]);
        });
        Ok(own)
    }

    /// The same for all from those of the part; 0 for the others
    fn of_all(&self, cx: &Context<'_>, part: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut all = try_vec(0.0, 3 * self.own.len())?;
        let part = part.as_chunks::<3>().0;
        change(cx.pool, [all.as_chunks_mut::<3>().0], |piece, [to]| {
            for (to, node) in to.iter_mut().zip(&self.own[piece]).filter(|(_, node)| **node != NONE) {
                *to = part[*node as usize];
            }
        });
        Ok(all)
    }
}

/// What a load does to the part while it moves, as the kinds of movements that the loads of the job stand for
struct Loaded {
    job: Optimization,
    at: AtPart,
    stress: StressForces,
}

impl Part for Loaded {
    fn kinds(&self) -> usize {
        self.job.loads()
    }

    fn displace(&mut self, cx: &Context<'_>, kind: usize, force: &[f64], tolerance: f64) -> Result<Rough, JobError> {
        let force = self.at.of_all(cx, force)?;
        let moved = self.job.displace_roughly(cx, kind, &force, tolerance)?;
        let Rough { displacement, left } = moved.ok_or_else(loose)?;
        Ok(Rough {
            displacement: self.at.of_part(cx, &displacement)?,
            left: self.at.of_part(cx, &left)?,
        })
    }

    fn forces(&self, cx: &Context<'_>, _: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        self.stress.on(cx.pool, u)
    }

    fn excess(&self, cx: &Context<'_>, _: usize, u: &[f64]) -> Result<Option<Vec<f64>>, JobError> {
        self.stress.excess_on(cx.pool, u).map(Some)
    }
}

fn loose() -> JobError {
    JobError::BadInput(
        "no solution was found: the part can still move on its supports, hangs together too loosely or is too thin for its cells"
            .into(),
    )
}

#[derive(Clone, Debug)]
pub struct Buckled {
    /// So many times the load
    pub factor: f64,
    /// Which of the kinds of movements, counted from 0
    pub kind: usize,
    /// For each node of the grid where it moves, and 0 beside the part
    pub shape: Vec<f64>,
    /// At each node, how much the material is deformed then, relative to other nodes
    pub strain: Vec<f32>,
    /// Of the place that buckles, in cells; `None` where it ends on the borders of cells
    pub thickness: Option<f64>,
}

/// The search for the smallest factors
pub struct Buckling {
    part: Loaded,
    search: Search,
    grid: Grid,
    kinds: Vec<Mirrored>,
}

impl Buckling {
    /// Of the part that is solid where the `density`, one value for each node of the `grid`, exceeds `level`, and where a load acts. The `job` is
    /// one on this grid, which may be a share of the part: its first load is the one that grows, and how this goes on beyond the grid under each of
    /// them, as in `kinds`, says which movements are looked for.
    pub fn new(
        cx: &Context<'_>,
        mut job: Optimization,
        (grid, material): (Grid, Material),
        kinds: Vec<Mirrored>,
        (mut density, level): (Vec<f64>, f64),
        wanted: usize,
    ) -> Result<Self, JobError> {
        let load = job
            .load(0)?
            .ok_or_else(|| JobError::BadInput("there is no load".into()))?;
        let least = ROUNDING * load.iter().fold(0.0, |most: f64, f| most.max(f.abs()));
        for (rho, force) in density.iter_mut().zip(load.as_chunks::<3>().0) {
            if *rho <= level && force.iter().any(|f| f.abs() > least) {
                *rho = 1.0;
            }
        }
        drop(load);
        let filled = job.place_density(cx, density, level)?.in_cells;
        let load = job.load(0)?.map_or(vec![], |load| load.into_owned());
        let moved = job.displace(cx, 0, &load, false)?.ok_or_else(loose)?;
        let (cells, nodes) = with_material(&grid, &filled)?;
        let at = AtPart::new(nodes, grid.node_count())?;
        let own = |node: usize| at.own[node];
        let stress = StressForces::new(cx.pool, &grid, material, &filled, &moved, cells, (&own, at.nodes.len()))?;
        let all = grid.places()?;
        let places = try_collect(at.nodes.iter().map(|node| all[*node as usize]))?;
        let least = stress.least;
        let part = Loaded { job, at, stress };
        let others = smooth_of_all_kinds(&places, part.kinds())?;
        let search = Search::new(cx, &part, (wanted, least), vec![], &others)?;
        Ok(Self {
            search: search.exact(EXACT).among_many(),
            part,
            grid,
            kinds,
        })
    }

    /// Solves for one force. Those found at the end, the smallest factor first
    pub fn step(&mut self, cx: &Context<'_>) -> Result<Option<Vec<Buckled>>, JobError> {
        let Some(found) = self.search.step(cx, &mut self.part)? else {
            return Ok(None);
        };
        found
            .into_iter()
            .map(|one| self.buckled(cx, &one.by_1()))
            .collect::<Result<_, _>>()
            .map(Some)
    }

    fn buckled(&self, cx: &Context<'_>, Found { value, kind, shape }: &Found) -> Result<Buckled, JobError> {
        let Self { part, grid, kinds, .. } = self;
        let like = &kinds[*kind];
        let count = grid.cells.map(|c| c + 1);
        let beyond = |node: usize| {
            let at = crate::discretization::place(count, part.at.nodes[node] as usize);
            std::array::from_fn(|d| like[d].filter(|_| at[d] + 1 == count[d]))
        };
        let own = part.stress.strain_at(cx.pool, shape, beyond)?;
        let mut strain = try_vec(0.0, grid.node_count())?;
        for (node, x) in part.at.nodes.iter().zip(own) {
            strain[*node as usize] = x;
        }
        let halved = like.map(|like: Option<Loads>| like.is_some());
        Ok(Buckled {
            factor: 1.0 / value,
            kind: *kind,
            shape: part.at.of_all(cx, shape)?,
            strain,
            thickness: part.stress.thickness_at(cx.pool, grid.cells, shape, halved)?,
        })
    }

    /// Those of the grid that are at the part
    pub fn nodes(&self) -> &[u32] {
        &self.part.at.nodes
    }

    /// If the search was given up before the next one was exact: the part buckles under about so many times the load, or less.
    pub fn at_most(&self) -> Option<f64> {
        self.search.open().map(|value| 1.0 / value)
    }
}
