//! The slowest natural vibrations of a finished part in a grid of cubes, and how it moves with each: K u = ω² M u with the stiffness K and the
//! masses M. The search finds the largest 1 / ω² first.

use super::{Acts, AtPart, Moving, loose, with_material};
use crate::discretization::Grid;
use crate::eigen::{Found, Part, Search};
use crate::job::{Context, JobError, room_for, try_collect};
use crate::masses::{Component, Masses};
use crate::opt::Optimization;
use crate::opt::vibration::frequency_of;
use crate::problem::Swinging;
use crate::symmetry::{Loads, Mirrored};
use crate::vector::dot;

/// Of values that are 0 but for rounding, relative to the first, nothing moves.
const NOTHING: f64 = 1e-6;

impl Acts for Masses {
    fn on(&self, cx: &Context<'_>, _: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        self.on(cx.pool, u)
    }
}

#[derive(Clone, Debug)]
pub struct Vibration {
    pub frequency: f64,
    /// Which of the kinds of movements, counted from 0
    pub kind: usize,
    /// For each node of the grid, and 0 beside the part
    pub shape: Vec<f64>,
    /// Of all the mass, the share that swings along when the supports are shaken along x, y and z: 0 to 1, and over all vibrations at most 1
    pub moving: [f64; 3],
}

/// The search for the lowest frequencies
pub struct Vibrations {
    part: Moving<Masses>,
    search: Search,
    kinds: Vec<Mirrored>,
    /// Of all that is computed
    mass: f64,
}

impl Vibrations {
    /// Of the part that is solid where the `density`, one value for each node of the `grid`, exceeds `level`. `job` and `kinds` as for
    /// [`Buckling::new`](super::buckling::Buckling::new); the loads only say which bodies count and what bolts
    /// touch. The `first` is that of the first kind.
    pub fn new(
        cx: &Context<'_>,
        mut job: Optimization,
        grid: Grid,
        (kinds, first): (Vec<Mirrored>, usize),
        (density, level): (Vec<f64>, f64),
        Swinging {
            density: heavy,
            carried,
        }: &Swinging,
        wanted: usize,
    ) -> Result<Self, JobError> {
        let volumes = job.place_density(cx, density, level)?;
        let (_, nodes) = with_material(&grid, &volumes.in_cells)?;
        let at = AtPart::new(nodes, grid.node_count())?;
        let own = at.nodes.iter().map(|node| heavy * volumes.of_nodes[*node as usize]);
        let own: Vec<f64> = try_collect(own)?;
        let mut components = room_for(carried.len())?;
        for one in carried {
            let holds = |(node, share): &&(u32, f64)| *share > 0.0 && volumes.of_nodes[*node as usize] > 0.0;
            let shares = one.shares.iter().filter(holds);
            let shares: Vec<_> = shares.map(|(node, share)| (at.own[*node as usize], *share)).collect();
            if shares.is_empty() {
                return Err(JobError::BadInput("a mass is not joined to a support".into()));
            }
            components.push(Component { shares, ..one.clone() });
        }
        let mass = own.iter().chain(components.iter().map(|one| &one.mass)).sum();
        let acts = Masses::new(own, &at.places(&grid)?, &components)?;
        let part = Moving {
            job,
            at,
            acts,
            kinds: kinds.len(),
            first,
        };
        let others = part.at.smooth(&grid, part.kinds())?;
        let search = Search::new(cx, &part, (wanted, 0.0), vec![], &others)?;
        Ok(Self {
            search,
            part,
            kinds,
            mass,
        })
    }

    /// Solves for one force. Those found at the end, the slowest first
    pub fn step(&mut self, cx: &Context<'_>) -> Result<Option<Vec<Vibration>>, JobError> {
        let Some(found) = self.search.step(cx, &mut self.part)? else {
            return Ok(None);
        };
        let first = found.first().map_or(0.0, |one| one.value);
        let moves = found.into_iter().filter(|one| one.value > NOTHING * first);
        moves
            .map(|one| self.vibration(cx, one.by_1()))
            .collect::<Result<_, _>>()
            .map(Some)
    }

    fn vibration(&mut self, cx: &Context<'_>, Found { value, kind, shape }: Found) -> Result<Vibration, JobError> {
        let Self { part, kinds, mass, .. } = self;
        let forces = part.acts.on(cx.pool, &shape)?;
        let swings = dot(cx.pool, &shape, &forces);
        let whole = part.at.of_all(cx, &shape)?;
        if !part.job.is_carried(cx, part.first + kind, &whole, swings / value)? {
            return Err(loose());
        }
        // What moves against its image beyond a plane cancels out.
        let cancels =
            |along: usize| (0..3).any(|d| kinds[kind][d].is_some_and(|like| (like == Loads::Reversed) != (d == along)));
        // (φ · M e)² / (φ · M φ) with a movement e of everything by 1 along one axis
        let moving = [0, 1, 2].map(|along| {
            if cancels(along) {
                return 0.0;
            }
            let all: f64 = forces.iter().skip(along).step_by(3).sum();
            all * all / (*mass * swings)
        });
        Ok(Vibration {
            frequency: frequency_of(value),
            kind,
            shape: whole,
            moving,
        })
    }

    /// Those of the grid that are at the part
    pub fn nodes(&self) -> &[u32] {
        &self.part.at.nodes
    }
}
