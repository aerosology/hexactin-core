//! How many times its load a finished part in a grid of cubes carries before its slender struts buckle, and how it moves then.

use super::{Acts, Moving, loose, with_material};
use crate::at_part::AtPart;
use crate::discretization::Grid;
use crate::eigen::{Found, Search};
use crate::grid::stress_forces::StressForces;
use crate::job::{Context, JobError, try_vec};
use crate::opt::Optimization;
use crate::problem::Material;
use crate::symmetry::{Loads, Mirrored};

/// A force below this share of the largest is left over from rounding.
const ROUNDING: f64 = 1e-6;
/// Of a movement, relative to its value
const EXACT: f64 = 0.01;

impl Acts for StressForces {
    fn on(&self, cx: &Context<'_>, _: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        self.on(cx.pool, u)
    }

    fn excess(&self, cx: &Context<'_>, u: &[f64]) -> Result<Option<Vec<f64>>, JobError> {
        self.excess_on(cx.pool, u).map(Some)
    }
}

#[derive(Clone, Debug)]
pub struct Buckled {
    /// So many times the load
    pub factor: f64,
    /// Which of the [kinds](Optimization::kinds) of movements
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
    part: Moving<StressForces>,
    search: Search,
    grid: Grid,
}

impl Buckling {
    /// Of the part that is solid where the `density`, one value for each node of the `grid`, exceeds `level`, and where a load acts. The `job` is
    /// one on this grid, which may be a share of the part, with [all kinds](crate::symmetry::Symmetry::with_all_kinds) of movements. Its first
    /// load is the one that grows; its contacts stay as they are.
    pub fn new(
        cx: &Context<'_>,
        mut job: Optimization,
        (grid, material): (Grid, Material),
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
        let stress = StressForces::new(cx.pool, &grid, material, &filled, &moved, cells, &at)?;
        let least = stress.least;
        let part = Moving { job, at, acts: stress };
        let others = part.smooth(&grid)?;
        let search = Search::new(cx, &part, (wanted, least), vec![], &others)?;
        Ok(Self {
            search: search.exact(EXACT).among_many(),
            part,
            grid,
        })
    }

    /// Solves for one force. Those found at the end, the smallest factor first
    pub fn step(&mut self, cx: &Context<'_>) -> Result<Option<Vec<Buckled>>, JobError> {
        let Some(found) = self.part.step(cx, &mut self.search)? else {
            return Ok(None);
        };
        found
            .into_iter()
            .map(|one| self.buckled(cx, &one.by_1()))
            .collect::<Result<_, _>>()
            .map(Some)
    }

    fn buckled(&self, cx: &Context<'_>, Found { value, kind, shape }: &Found) -> Result<Buckled, JobError> {
        let Self { part, grid, .. } = self;
        let like = &part.job.kinds()[*kind];
        let count = grid.cells.map(|c| c + 1);
        let beyond = |node: usize| {
            let at = crate::discretization::place(count, part.at.nodes[node] as usize);
            std::array::from_fn(|d| like[d].filter(|_| at[d] + 1 == count[d]))
        };
        let own = part.acts.strain_at(cx.pool, shape, beyond)?;
        let mut strain = try_vec(0.0, grid.node_count())?;
        for (node, x) in part.at.nodes.iter().zip(own) {
            strain[*node as usize] = x;
        }
        let halved = like.map(|like: Option<Loads>| like.is_some());
        Ok(Buckled {
            factor: 1.0 / value,
            kind: *kind,
            shape: part.of_all(cx, shape)?,
            strain,
            thickness: part.acts.thickness_at(cx.pool, grid.cells, shape, halved)?,
        })
    }

    /// Those of the grid that are at the part
    pub fn nodes(&self) -> &[u32] {
        &self.part.at.nodes
    }

    /// As [`Optimization::kinds`]
    pub fn kinds(&self) -> &[Mirrored] {
        self.part.job.kinds()
    }

    /// If the search was given up before the next one was exact: the part buckles under about so many times the load, or less.
    pub fn at_most(&self) -> Option<f64> {
        self.search.open().map(|value| 1.0 / value)
    }
}
