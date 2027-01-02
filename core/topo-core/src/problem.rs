//! The part with its loads and supports, and the parameters of the optimization. No unit is assumed; lengths, forces
//! and Young's modulus only have to fit together.

use crate::discretization::{Grid, number};
use crate::gradients::TOLERANCE;
use crate::job::{JobError, try_vec};
use crate::masses::Component;
use crate::symmetry::of_load;
use std::collections::BTreeSet;
use std::ops::Range;

/// Isotropic and linear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub young: f64,
    pub poisson: f64,
}

impl Material {
    pub fn shear(self) -> f64 {
        self.young / (2.0 * (1.0 + self.poisson))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Zone {
    #[default]
    Free,
    Solid,
    Void,
}

/// Springs between the ground and the piece of a face in one cell of a grid, or on a side of a cell of a free mesh.
/// They hold the displacement of the face itself: on the nodes around it they would also hold what lies up to a cell
/// behind the face, and make the part too stiff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSpring {
    pub cell: usize,
    /// ∫ Nᵢ Nⱼ over the piece, an area, for the shape functions of the corners in [`PAIRS`]. Corner `i` lies at `i & 1`,
    /// `i >> 1 & 1`, `i >> 2` along x, y and z; in a free mesh the corners are the nodes of the cell in their order, and
    /// entries beyond the last are 0.
    pub shape: [f64; 36],
    /// Per area along x, y and z: 0 where the face is free, infinite where it is held.
    ///
    /// The solver puts a layer of the material in series with it: 10 E(ρ) / h, where ρ is the mean physical density on
    /// the piece and h the longest edge of a cell, in a free mesh the edge of a cube as large as the cell. So nothing
    /// is held where there is no material: a stiff spring beside void would keep the solver from converging. The error
    /// of the layer goes away with the cells.
    pub stiffness: [f64; 3],
}

/// The corners `i` ≤ `j` of the entries in [`FaceSpring::shape`]: 00, 01, …, 07, 11, 12, …, 77.
pub const PAIRS: [(usize, usize); 36] = {
    let mut pairs = [(0, 0); 36];
    let mut n = 1;
    while n < 36 {
        let (i, j) = pairs[n - 1];
        pairs[n] = if j == 7 { (i + 1, i + 1) } else { (i, j + 1) };
        n += 1;
    }
    pairs
};

impl FaceSpring {
    /// The full symmetric matrix.
    pub fn matrix(&self) -> [[f64; 8]; 8] {
        let mut full = [[0.0; 8]; 8];
        for ((i, j), x) in PAIRS.into_iter().zip(self.shape) {
            (full[i][j], full[j][i]) = (x, x);
        }
        full
    }

    /// The sum of the matrix, as the shape functions add up to 1.
    pub fn area(&self) -> f64 {
        self.matrix().as_flattened().iter().sum()
    }
}

/// A piece of a face that something rigid touches without a gap: it holds only where the part pushes against it. Which
/// pieces do is found before the first iteration and follows the design from there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// Its shape should take the mean displacement of the piece only, or the search for the pieces that hold may not
    /// end.
    pub spring: FaceSpring,
    /// Where the part goes when it pushes, of length 1. The mean displacement of the piece decides.
    pub push: [f64; 3],
}

/// Which way a force of uncertain direction may point, with its size kept. Several turn independently of one another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Aim {
    /// Every direction is equally likely.
    Any,
    /// Turns around the axis `normal` (0 to 2), to which it is perpendicular. The angle is normally distributed; ±
    /// `angle` degrees, at most 90, are two standard deviations.
    Around { normal: usize, angle: f64 },
}

impl Aim {
    pub fn axes(self) -> [bool; 3] {
        match self {
            Self::Any => [true; 3],
            Self::Around { normal, .. } => std::array::from_fn(|axis| axis != normal),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Turning {
    /// What a force of 1 puts on each node, whichever way it points.
    pub spread: Vec<f64>,
    pub force: [f64; 3],
    pub aim: Aim,
}

/// What swings with the part, for its natural frequencies.
#[derive(Clone, Debug, PartialEq)]
pub struct Swinging {
    /// Mass per volume of solid material
    pub density: f64,
    pub carried: Vec<Component>,
}

/// More of these forces would need too many combinations of directions.
const MOST_TURNING: usize = 4;

/// In the numbering of the grid or mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub material: Material,
    /// Three per node. Several loads, one after another, are each solved for themselves.
    pub load: Vec<f64>,
    /// One above 0 for each load: an optimization then makes the weighted mean of their compliances small. Only the ratios count. Needed
    /// for several loads, unless they are only [evaluated](crate::opt::Optimization::evaluate).
    pub weights: Vec<f64>,
    /// With several loads the highest of their compliances, each times its weight, takes the place of the mean.
    pub worst: bool,
    /// Forces beside `load`. With one the goal is the mean compliance over their directions and how much it varies, see
    /// [`Parameters::conservatism`].
    pub turning: Vec<Turning>,
    /// Force per volume of solid material, its density times an acceleration: the weight of the part. It follows the
    /// density of the design and counts as a load itself. One for each load, or a single one that acts together with all of
    /// them; empty without.
    pub body_force: Vec<[f64; 3]>,
    /// Cells of a grid that it does not act on, in rising order: what hangs on the part by an edge or a corner would turn
    /// around it like a hinge.
    pub weightless: Vec<usize>,
    /// Held at zero, three per node.
    pub fixed: Vec<bool>,
    /// Stiffness against the ground (force per length), three per node; empty without springs.
    pub springs: Vec<f64>,
    /// A cell may have several; they add up.
    pub face_springs: Vec<FaceSpring>,
    pub contacts: Vec<Contact>,
    /// Nodes at which a [limited](Parameters::max_stress) or evaluated stress may be higher, one flag per node, or empty for none: at
    /// the edges of supports and loads the stress has no value of its own, it grows with every finer mesh.
    pub spared: Vec<bool>,
    /// One per cell.
    pub zones: Vec<Zone>,
    /// Empty, or the part is a mechanism: instead of its compliance becoming small, its output moves as far as it can.
    /// Three weights per node; the movement is the sum of the displacements times these. For the mean movement of a
    /// face they are the loads of a force of 1 spread over it.
    pub output: Vec<f64>,
    /// With it the slowest natural frequency is to become high, or is [limited](Parameters::least_frequency). The part then needs no load.
    pub swinging: Option<Swinging>,
}

fn require(ok: bool, what: impl FnOnce() -> String) -> Result<(), JobError> {
    if ok { Ok(()) } else { Err(JobError::BadInput(what())) }
}

impl Problem {
    /// Nothing is held or loaded yet.
    pub fn new(material: Material, cells: usize, nodes: usize) -> Result<Self, JobError> {
        Ok(Self {
            material,
            load: try_vec(0.0, 3 * nodes)?,
            weights: vec![],
            worst: false,
            turning: vec![],
            body_force: vec![],
            weightless: vec![],
            fixed: try_vec(false, 3 * nodes)?,
            springs: vec![],
            face_springs: vec![],
            contacts: vec![],
            spared: vec![],
            zones: try_vec(Zone::Free, cells)?,
            output: vec![],
            swinging: None,
        })
    }

    /// Whether a body force acts on the part under any load
    pub fn weighs(&self) -> bool {
        self.body_force.iter().any(|force| *force != [0.0; 3])
    }

    /// The body force beside the load `number`
    fn body_force_beside(&self, number: usize) -> [f64; 3] {
        match &self.body_force[..] {
            [] => [0.0; 3],
            forces => *of_load(forces, number),
        }
    }

    /// Refuses what cannot be solved, with a message for the user. A part that can still turn passes: only the solver
    /// notices that.
    pub fn check(&self, cells: usize, nodes: usize) -> Result<(), JobError> {
        let Material { young, poisson } = self.material;
        require(young.is_finite() && young > 0.0, || {
            format!("Young's modulus must be positive, not {young}")
        })?;
        require(poisson > -1.0 && poisson < 0.5, || {
            format!("Poisson's ratio must be between -1 and 0.5, not {poisson}")
        })?;

        let size = |name: &str, found: usize, wanted: usize| {
            require(found == wanted, || {
                format!("{found} values for the {name}, {wanted} needed")
            })
        };
        let loads = self.load.len() / (3 * nodes).max(1);
        size("loads", self.load.len(), 3 * nodes * loads.max(1))?;
        size("fixed components", self.fixed.len(), 3 * nodes)?;
        if !self.springs.is_empty() {
            size("springs", self.springs.len(), 3 * nodes)?;
        }
        size("zones", self.zones.len(), cells)?;
        if !self.spared.is_empty() {
            size("spared nodes", self.spared.len(), nodes)?;
        }

        require(self.load.iter().all(|f| f.is_finite()), || {
            "a load is not a number".into()
        })?;
        require(self.springs.iter().all(|k| k.is_finite() && *k >= 0.0), || {
            "a spring needs a stiffness of zero or more".into()
        })?;
        let on_faces = || self.face_springs.iter().chain(self.contacts.iter().map(|c| &c.spring));
        for spring in on_faces() {
            require(spring.cell < cells, || {
                format!("a spring on cell {}, but there are {cells}", spring.cell)
            })?;
            let (area, matrix) = (spring.area(), spring.matrix());
            require(
                area.is_finite() && area > 0.0 && (0..8).all(|i| matrix[i][i] >= 0.0),
                || "a spring needs a positive area".into(),
            )?;
            require(spring.stiffness.iter().all(|k| *k >= 0.0), || {
                "a spring needs a stiffness of zero or more".into()
            })?;
        }
        require(self.contacts.iter().flat_map(|c| c.push).all(f64::is_finite), || {
            "a direction to push in is not a number".into()
        })?;
        for (axis, name) in ["x", "y", "z"].into_iter().enumerate() {
            let held = self.fixed.iter().skip(axis).step_by(3).any(|f| *f)
                || self.springs.iter().skip(axis).step_by(3).any(|k| *k > 0.0)
                || on_faces().any(|s| s.stiffness[axis] > 0.0);
            require(held, || {
                format!("nothing holds the part in the {name} direction: add a support")
            })?;
        }
        require(loads == 1 || self.output.is_empty(), || {
            "a mechanism can have one load only".into()
        })?;
        require(self.weights.is_empty() || self.weights.len() == loads, || {
            format!("{} weights for {loads} loads", self.weights.len())
        })?;
        require(self.weights.iter().all(|w| w.is_finite() && *w > 0.0), || {
            "the weight of a load must be above 0".into()
        })?;
        self.check_turning(nodes)?;
        let of_load = |n: usize, what: &str| match loads {
            1 => what.to_string(),
            _ => format!("load {}: {what}", n + 1),
        };
        require(self.body_force.iter().flatten().all(|f| f.is_finite()), || {
            "the force per volume is not a number".into()
        })?;
        require(self.body_force.len() <= 1 || self.body_force.len() == loads, || {
            "the force per volume needs a single value or one for each load".into()
        })?;
        for (n, load) in self.load.chunks_exact(3 * nodes).enumerate() {
            require(
                load.iter().any(|f| *f != 0.0)
                    || n > 0 && self.weights.is_empty()
                    || !self.turning.is_empty()
                    || self.body_force_beside(n) != [0.0; 3]
                    || self.swinging.is_some(),
                || of_load(n, "there is no load: add a force"),
            )?;
        }
        let moves = |turning: &Turning| {
            let mut held = turning.spread.iter().zip(self.fixed.as_chunks::<3>().0);
            let axes = turning.aim.axes();
            held.any(|(spread, fixed)| *spread != 0.0 && (0..3).any(|c| axes[c] && !fixed[c]))
        };
        let sags = |n| {
            let force = self.body_force_beside(n);
            let mut nodes = self.fixed.as_chunks::<3>().0.iter();
            force != [0.0; 3] && nodes.any(|fixed| (0..3).any(|c| force[c] != 0.0 && !fixed[c]))
        };
        for (n, load) in self.load.chunks_exact(3 * nodes).enumerate() {
            require(
                load.iter().zip(&self.fixed).any(|(f, fixed)| *f != 0.0 && !fixed)
                    || self.turning.iter().any(moves)
                    || n > 0 && self.weights.is_empty()
                    || sags(n)
                    || self.swinging.is_some(),
                || of_load(n, "all loads act on fixed places, where they do nothing"),
            )?;
        }
        require(self.zones.contains(&Zone::Free), || {
            "the solid and void zones leave nothing to optimize".into()
        })?;
        if !self.output.is_empty() {
            size("output", self.output.len(), 3 * nodes)?;
            require(self.output.iter().all(|w| w.is_finite()), || {
                "a weight of the output is not a number".into()
            })?;
            require(
                self.output
                    .iter()
                    .zip(&self.fixed)
                    .any(|(w, fixed)| *w != 0.0 && !fixed),
                || "the output is on fixed places, where nothing can move".into(),
            )?;
        }
        self.check_swinging(nodes)
    }

    fn check_swinging(&self, nodes: usize) -> Result<(), JobError> {
        let Some(Swinging { density, carried }) = &self.swinging else {
            return Ok(());
        };
        require(self.output.is_empty() && self.turning.is_empty(), || {
            "a natural frequency goes neither with a mechanism nor with forces of uncertain direction".into()
        })?;
        require(density.is_finite() && *density > 0.0, || {
            "the mass per volume must be above 0".into()
        })?;
        for Component { mass, at, shares } in carried {
            require(
                mass.is_finite() && *mass > 0.0 && at.iter().all(|x| x.is_finite()),
                || "a mass must be above 0 and have a place".into(),
            )?;
            let fits = |(node, share): &(u32, f64)| (*node as usize) < nodes && share.is_finite();
            require(shares.iter().all(fits), || "a mass is not joined to the part".into())?;
        }
        Ok(())
    }

    fn check_turning(&self, nodes: usize) -> Result<(), JobError> {
        if self.turning.is_empty() {
            return Ok(());
        }
        require(self.load.len() == 3 * nodes && self.weights.is_empty(), || {
            "a force of uncertain direction cannot be computed in load cases: fix its direction".into()
        })?;
        let number = self.turning.len();
        require(number <= MOST_TURNING, || {
            format!("{number} forces have an uncertain direction, but only {MOST_TURNING} can: fix that of the others")
        })?;
        require(self.output.is_empty(), || {
            "the forces of a mechanism cannot have an uncertain direction".into()
        })?;
        // Which contacts hold would differ between directions, and the loads would no longer add up.
        require(self.contacts.is_empty(), || {
            "a bolt only holds where the part pushes on it, which cannot be computed for an uncertain direction: use another support or fix the direction".into()
        })?;
        for Turning { spread, force, aim } in &self.turning {
            require(spread.len() == nodes, || {
                format!("{} values for the spread of a force, {nodes} needed", spread.len())
            })?;
            require(spread.iter().chain(force).all(|x| x.is_finite()), || {
                "a load is not a number".into()
            })?;
            require(*force != [0.0; 3], || "a force of zero has no direction".into())?;
            if let Aim::Around { normal, angle } = aim {
                require((0.0..=90.0).contains(angle), || {
                    format!("a force can turn by 0 to 90 degrees, not {angle}")
                })?;
                let largest = force.iter().fold(0.0, |most: f64, f| most.max(f.abs()));
                // The margin is for rounding only.
                require(force.get(*normal).is_some_and(|f| f.abs() <= 1e-9 * largest), || {
                    "a force can only turn in a plane that it lies in".into()
                })?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

/// A condition at a place, the union of the blocks, before it becomes numbers per node.
#[derive(Clone, Debug, PartialEq)]
pub enum Condition {
    /// Holds the chosen components.
    Fixed { blocks: Vec<Block>, components: [bool; 3] },
    /// A force per area on every outer cell side whose four nodes all lie in one of the blocks, shared equally among
    /// the four. Several loads on one side add up. Only whole sides count, as in the Python version, so the total force
    /// depends on the mesh unless the blocks end on cell borders.
    Load { blocks: Vec<Block>, traction: [f64; 3] },
    /// Along x, y and z on the same sides, with this stiffness for all of them together.
    Spring { blocks: Vec<Block>, stiffness: [f64; 3] },
    /// Makes the part a mechanism: the mean movement of the same sides in this direction, whose length counts as well,
    /// is to become large. Several outputs add up.
    Output { blocks: Vec<Block>, direction: [f64; 3] },
    /// All cells whose center lies in the blocks. The last zone on a cell counts.
    Zone { blocks: Vec<Block>, zone: Zone },
}

impl Grid {
    /// Refuses a condition that reaches nothing. A place on the edge of a block counts as inside even when rounding
    /// puts it 1e-9 cells outside.
    pub fn problem(&self, material: Material, conditions: &[Condition]) -> Result<Problem, JobError> {
        self.check()?;
        let nodes = self.node_count();
        let mut problem = Problem::new(material, self.cell_count(), nodes)?;
        let node = self.cells.map(|c| c + 1);
        for (n, condition) in conditions.iter().enumerate() {
            let mut reached = false;
            match condition {
                Condition::Fixed { blocks, components } => {
                    for block in blocks {
                        each(block.points(self, 0.0), |at| {
                            for (c, held) in components.iter().enumerate() {
                                problem.fixed[3 * number(node, at) + c] |= held;
                                reached |= held;
                            }
                        });
                    }
                }
                Condition::Load { blocks, traction } => {
                    reached = self.spread(&self.sides_in(blocks), *traction, &mut problem.load);
                }
                Condition::Spring { blocks, stiffness } => {
                    let sides = self.sides_in(blocks);
                    if problem.springs.is_empty() {
                        problem.springs = try_vec(0.0, 3 * nodes)?;
                    }
                    reached = self.spread(&sides, self.by_area(&sides, *stiffness), &mut problem.springs);
                }
                Condition::Output { blocks, direction } => {
                    let sides = self.sides_in(blocks);
                    if problem.output.is_empty() {
                        problem.output = try_vec(0.0, 3 * nodes)?;
                    }
                    reached = self.spread(&sides, self.by_area(&sides, *direction), &mut problem.output);
                }
                Condition::Zone { blocks, zone } => {
                    for block in blocks {
                        each(block.points(self, 0.5), |at| {
                            problem.zones[number(self.cells, at)] = *zone;
                            reached = true;
                        });
                    }
                }
            }
            require(reached, || {
                let no_side = "no whole cell side of the surface lies in its place";
                let (what, place) = match condition {
                    Condition::Fixed { .. } => ("support", "no node lies in its place, or it holds no direction"),
                    Condition::Load { .. } => ("load", no_side),
                    Condition::Spring { .. } => ("spring", no_side),
                    Condition::Output { .. } => ("output", no_side),
                    Condition::Zone { .. } => ("zone", "no center of a cell lies in its place"),
                };
                format!("condition {} ({what}) reaches nothing: {place}", n + 1)
            })?;
        }
        Ok(problem)
    }

    fn spread(&self, sides: &BTreeSet<Side>, value: [f64; 3], to: &mut [f64]) -> bool {
        for side in sides {
            for corner in side.nodes() {
                let node = 3 * number(self.cells.map(|c| c + 1), corner);
                for (to, value) in to[node..].iter_mut().zip(value) {
                    *to += value * self.area(side) / 4.0;
                }
            }
        }
        !sides.is_empty()
    }

    fn area(&self, side: &Side) -> f64 {
        side.across().map(|d| self.size[d]).iter().product()
    }

    fn by_area(&self, sides: &BTreeSet<Side>, value: [f64; 3]) -> [f64; 3] {
        let area: f64 = sides.iter().map(|side| self.area(side)).sum();
        value.map(|x| x / area)
    }

    fn sides_in(&self, blocks: &[Block]) -> BTreeSet<Side> {
        let mut sides = BTreeSet::new();
        for block in blocks {
            let nodes = block.points(self, 0.0);
            for axis in 0..3 {
                for end in [0, self.cells[axis]] {
                    if !nodes[axis].contains(&end) {
                        continue;
                    }
                    // A side reaches from its first node to the next one in both directions.
                    let mut first = nodes.clone().map(|r| r.start..r.end.saturating_sub(1));
                    first[axis] = end..end + 1;
                    each(first, |first| {
                        sides.insert(Side { axis, first });
                    });
                }
            }
        }
        sides
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Side {
    axis: usize,
    first: [usize; 3],
}

impl Side {
    fn across(self) -> [usize; 2] {
        [(self.axis + 1) % 3, (self.axis + 2) % 3]
    }

    fn nodes(self) -> [[usize; 3]; 4] {
        let [a, b] = self.across();
        [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(da, db)| {
            let mut node = self.first;
            node[a] += da;
            node[b] += db;
            node
        })
    }
}

impl Block {
    /// The nodes (`shift` 0) or centers of cells (`shift` 0.5) in the block, as ranges along x, y and z.
    fn points(&self, grid: &Grid, shift: f64) -> [Range<usize>; 3] {
        std::array::from_fn(|d| {
            let place = |x: f64| (x - grid.origin[d]) / grid.size[d] - shift;
            let count = grid.cells[d] + usize::from(shift == 0.0);
            // A conversion to an integer ends at 0, and a place that is not a number holds nothing.
            let first = (place(self.min[d]) - ROUNDING).ceil().max(0.0) as usize;
            let end = (place(self.max[d]) + ROUNDING + 1.0).floor() as usize;
            if self.min[d].is_nan() {
                0..0
            } else {
                first..end.min(count)
            }
        })
    }
}

/// How far outside a block, in cells, a place still counts as inside.
const ROUNDING: f64 = 1e-9;

fn each(ranges: [Range<usize>; 3], mut visit: impl FnMut([usize; 3])) {
    let [x, y, z] = ranges;
    for k in z {
        for j in y.clone() {
            for i in x.clone() {
                visit([i, j, k]);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    pub volume_fraction: f64,
    /// Exponent p of the stiffness ε + (1 - ε) ρᵖ.
    pub penalty: f64,
    /// Relative to the material.
    pub epsilon: f64,
    /// R of the filter (R² K + M), a length.
    pub filter_radius: f64,
    /// Of a cell density in one iteration.
    pub move_limit: f64,
    /// β starts at 1 and doubles in every iteration whose number is a multiple of this…
    pub beta_interval: usize,
    /// …as long as it is below this.
    pub beta_max: f64,
    /// Counted from the very first iteration, also after a resume.
    pub max_iterations: usize,
    /// Converged when no cell density changes by more than this, with a limited stress by more than this share of what one may change by, as far
    /// as that is below the move limit. With a limited displacement or stress not before β has reached 8 or its maximum, and only after a look at
    /// the finished part, which has to carry the loads.
    pub tolerance: f64,
    /// Needed for a mechanism, and only there: the most compliance, load times displacement. Without a limit the part
    /// would only give way.
    pub max_compliance: Option<f64>,
    /// The part becomes as light as possible instead of as stiff as possible, and no place in it moves farther than this
    /// length. The volume fraction then has to be 1. The run finds its own even density to start with.
    pub max_displacement: Option<f64>,
    /// The part becomes as light as possible, and nowhere in it is the von Mises stress higher than this, except where the
    /// problem [spares](Problem::spared) it. As for the displacement. Any of the limits can be set together.
    pub max_stress: Option<f64>,
    /// The part becomes as light as possible, and its slowest natural frequency is at least this. Needs [`Problem::swinging`].
    pub least_frequency: Option<f64>,
    /// With [`Problem::turning`], and needed there, 0 to 1: weight of the standard deviation of the compliance beside
    /// its mean.
    pub conservatism: Option<f64>,
    /// For a free mesh only: hexahedra get modes of their own to bend with (incompatible modes). One or
    /// two of them through a thin wall are then more accurate than eight without.
    pub bending_modes: bool,
    /// The solver of each iteration ends once its residual is this share of that without a displacement. Without one it is 1e-8, and the
    /// result at the end is solved with that anyway.
    pub solver_tolerance: Option<f64>,
}

impl Parameters {
    /// Whether the part becomes as light as possible instead of as stiff as possible
    pub fn has_limit(&self) -> bool {
        self.max_displacement
            .or(self.max_stress)
            .or(self.least_frequency)
            .is_some()
    }

    pub fn solver_tolerance(&self) -> f64 {
        self.solver_tolerance.unwrap_or(TOLERANCE)
    }

    pub fn check(&self) -> Result<(), JobError> {
        let share = |name: &str, x: f64| {
            require(x > 0.0 && x <= 1.0, || {
                format!("the {name} must be above 0 and at most 1, not {x}")
            })
        };
        let positive = |name: &str, x: f64| {
            require(x.is_finite() && x > 0.0, || {
                format!("the {name} must be positive, not {x}")
            })
        };
        let from_one = |name: &str, x: f64| {
            require(x.is_finite() && x >= 1.0, || {
                format!("the {name} must be at least 1, not {x}")
            })
        };
        share("volume fraction", self.volume_fraction)?;
        from_one("penalty", self.penalty)?;
        share("stiffness of the void", self.epsilon)?;
        positive("filter radius", self.filter_radius)?;
        share("move limit", self.move_limit)?;
        from_one("β interval", self.beta_interval as f64)?;
        from_one("largest β", self.beta_max)?;
        from_one("number of iterations", self.max_iterations as f64)?;
        positive("tolerance", self.tolerance)?;
        self.max_compliance
            .map_or(Ok(()), |most| positive("limit of the compliance", most))?;
        self.max_displacement
            .map_or(Ok(()), |most| positive("limit of the displacement", most))?;
        self.max_stress
            .map_or(Ok(()), |most| positive("limit of the stress", most))?;
        self.least_frequency
            .map_or(Ok(()), |least| positive("least natural frequency", least))?;
        require(self.conservatism.is_none_or(|x| (0.0..=1.0).contains(&x)), || {
            "the conservatism must be between 0 and 1".into()
        })?;
        require(
            self.solver_tolerance.is_none_or(|x| (1e-10..=1e-5).contains(&x)),
            || "the tolerance of the solver must be between 1e-10 and 1e-5".into(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn problem() -> Problem {
        let material = Material {
            young: 100.0,
            poisson: 0.25,
        };
        let mut problem = Problem::new(material, 1, 8).unwrap();
        problem.fixed[..3].fill(true);
        problem.load[23] = -1.0;
        problem
    }

    /// Empty when the problem is accepted.
    fn refusal(change: impl FnOnce(&mut Problem)) -> String {
        let mut problem = problem();
        change(&mut problem);
        problem.check(1, 8).err().map_or(String::new(), |e| e.to_string())
    }

    #[test]
    fn a_complete_problem_is_accepted() {
        assert_eq!(refusal(|_| ()), "");
    }

    #[test]
    fn a_spring_holds_like_a_support() {
        let on_springs = |p: &mut Problem| {
            p.fixed.fill(false);
            p.springs = vec![0.0; 24];
            p.springs[..3].fill(5.0);
        };
        assert_eq!(refusal(on_springs), "");
    }

    const ON_FACE: FaceSpring = FaceSpring {
        cell: 0,
        shape: [1.0 / 64.0; 36],
        stiffness: [5.0; 3],
    };

    #[test]
    fn a_spring_over_a_face_holds_like_a_support() {
        let held = |stiffness| {
            refusal(|p| {
                p.fixed.fill(false);
                p.face_springs = vec![FaceSpring { stiffness, ..ON_FACE }];
            })
        };
        assert_eq!(held([5.0; 3]), "");
        assert_eq!(held([f64::INFINITY; 3]), "");
        assert!(held([5.0, 0.0, 5.0]).contains("y direction"));
    }

    #[test]
    fn what_is_missing_is_named() {
        let says = |text: &str, change: fn(&mut Problem)| {
            let message = refusal(change);
            assert!(message.contains(text), "{message:?} does not contain {text:?}");
        };
        says("Young", |p| p.material.young = 0.0);
        says("Young", |p| p.material.young = f64::NAN);
        says("Poisson", |p| p.material.poisson = 0.5);
        says("Poisson", |p| p.material.poisson = f64::NAN);
        says("23 values for the loads, 24 needed", |p| p.load.truncate(23));
        says("fixed components", |p| p.fixed.clear());
        says("springs", |p| p.springs = vec![1.0]);
        says("zones", |p| p.zones.clear());
        says("not a number", |p| p.load[3] = f64::INFINITY);
        says("stiffness of zero or more", |p| p.springs = vec![-1.0; 24]);
        says("on cell 1", |p| {
            p.face_springs = vec![FaceSpring { cell: 1, ..ON_FACE }]
        });
        for shape in [
            [f64::NAN; 36],
            [0.0; 36],
            std::array::from_fn(|entry| if entry == 8 { -0.1 } else { 1.0 }),
        ] {
            let message = refusal(|p| p.face_springs = vec![FaceSpring { shape, ..ON_FACE }]);
            assert!(message.contains("positive area"), "{message:?}");
        }
        says("stiffness of zero or more", |p| {
            p.face_springs = vec![FaceSpring {
                stiffness: [-1.0; 3],
                ..ON_FACE
            }];
        });
        says("stiffness of zero or more", |p| {
            p.face_springs = vec![FaceSpring {
                stiffness: [f64::NAN; 3],
                ..ON_FACE
            }];
        });
        says("y direction", |p| p.fixed[1] = false);
        says("no load", |p| p.load.fill(0.0));
        says("fixed places", |p| p.fixed[23] = true);
        says("nothing to optimize", |p| p.zones[0] = Zone::Solid);
        says("23 values for the output, 24 needed", |p| p.output = vec![1.0; 23]);
        says("weight of the output", |p| p.output = vec![f64::NAN; 24]);
        says("nothing can move", |p| {
            p.output = vec![0.0; 24];
            p.output[..3].fill(1.0);
        });
        assert_eq!(refusal(|p| p.load.extend_from_within(..)), "");
        says("load 2: there is no load", |p| p.load.extend([0.0; 24]));
        says("load 2: all loads act on fixed places", |p| {
            p.load.extend([1.0; 3]);
            p.load.extend([0.0; 21]);
        });
        says("one load only", |p| {
            p.load.extend_from_within(..);
            p.output = vec![1.0; 24];
        });
    }

    #[test]
    fn a_direction_that_cannot_be_uncertain_is_named() {
        let around = |normal, angle| Aim::Around { normal, angle };
        let says = |text: &str, force, aim, change: fn(&mut Problem)| {
            let message = refusal(|p| {
                p.load.fill(0.0);
                p.turning = vec![Turning {
                    spread: vec![1.0; 8],
                    force,
                    aim,
                }];
                change(p);
            });
            assert!(
                message.contains(text) && message.is_empty() == text.is_empty(),
                "{message:?} does not say {text:?}"
            );
        };
        let down = [0.0, 0.0, -1.0];
        says("", down, Aim::Any, |_| ());
        says("", down, around(0, 90.0), |p| p.turning = vec![p.turning[0].clone(); 4]);
        says("5 forces", down, Aim::Any, |p| {
            p.turning = vec![p.turning[0].clone(); 5];
        });
        says("force of zero", [0.0; 3], Aim::Any, |_| ());
        says("not a number", [f64::NAN; 3], Aim::Any, |_| ());
        says("in a plane that it lies in", down, around(2, 10.0), |_| ());
        says("in a plane that it lies in", down, around(3, 10.0), |_| ());
        says("not 91", down, around(0, 91.0), |_| ());
        says("not NaN", down, around(0, f64::NAN), |_| ());
        says("7 values for the spread", down, Aim::Any, |p| {
            p.turning[0].spread = vec![1.0; 7]
        });
        says("mechanism", down, Aim::Any, |p| p.output = vec![1.0; 24]);
        says("in load cases", down, Aim::Any, |p| p.load = vec![1.0; 48]);
        says("a bolt", down, Aim::Any, |p| {
            p.contacts = vec![Contact {
                spring: ON_FACE,
                push: [1.0, 0.0, 0.0],
            }];
        });
        says("fixed places", down, Aim::Any, |p| {
            p.turning[0].spread[1..].fill(0.0);
        });
        // It never acts along x, the only direction in which the places are free.
        says("fixed places", down, around(0, 10.0), |p| {
            p.fixed.iter_mut().skip(1).step_by(3).for_each(|f| *f = true);
            p.fixed.iter_mut().skip(2).step_by(3).for_each(|f| *f = true);
        });
    }

    const GRID: Grid = Grid {
        cells: [5, 2, 2],
        size: [0.5, 1.0, 2.0],
        origin: [10.0, 0.0, -2.0],
    };
    const MATERIAL: Material = Material {
        young: 1.0,
        poisson: 0.3,
    };

    fn place(min: [f64; 3], max: [f64; 3]) -> Vec<Block> {
        vec![Block { min, max }]
    }

    fn conditions(conditions: &[Condition]) -> Problem {
        GRID.problem(MATERIAL, conditions).unwrap()
    }

    /// Sides of 0.5 × 1 on the top and of 1 × 2 at the end, each condition over both.
    #[test]
    fn springs_and_outputs_are_meant_for_all_sides_together() {
        let block = |min, max| Block { min, max };
        let blocks = vec![
            block([10.0, 0.0, 2.0], [12.5, 2.0, 2.0]),
            block([12.5, 0.0, -2.0], [12.5, 2.0, 2.0]),
        ];
        let conditions = [
            Condition::Spring {
                blocks: blocks.clone(),
                stiffness: [3.0, 0.0, 7.0],
            },
            Condition::Output {
                blocks,
                direction: [0.0, -1.0, 0.0],
            },
        ];
        let problem = GRID.problem(MATERIAL, &conditions).unwrap();
        let sum = |values: &[f64]| [0, 1, 2].map(|c| values.iter().skip(c).step_by(3).sum::<f64>());
        let close = |a: [f64; 3], b: [f64; 3]| assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12), "{a:?}");
        close(sum(&problem.springs), [3.0, 0.0, 7.0]);
        close(sum(&problem.output), [0.0, -1.0, 0.0]);
        // The top has 5 of the 13 parts of the area, a quarter of one side at its corner.
        assert!((problem.output[3 * 36 + 1] + 0.5 / 13.0 / 4.0).abs() < 1e-12);
    }

    #[test]
    fn a_support_holds_the_nodes_in_its_blocks() {
        let blocks = place([9.0, 0.0, -2.0], [10.5 - 1e-10, 0.0, 9.0]);
        let components = [true, false, true];
        let fixed = conditions(&[Condition::Fixed { blocks, components }]).fixed;
        let held: Vec<usize> = (0..fixed.len()).filter(|i| fixed[*i]).collect();
        // x = 10 and 10.5 at y = 0 on three levels of 18 nodes; components 0 and 2
        let expected: Vec<usize> = [0, 1, 18, 19, 36, 37].iter().flat_map(|n| [3 * n, 3 * n + 2]).collect();
        assert_eq!(held, expected);
    }

    #[test]
    fn a_load_is_spread_over_whole_sides() {
        let traction = [0.0, 0.0, -3.0];
        let on = |blocks| conditions(&[Condition::Load { blocks, traction }]).load;
        // The side x = 12.5, y from 0 to 1.7: only the cells up to y = 1 lie inside, on both levels.
        let load = on(place([12.5, 0.0, -2.0], [12.5, 1.7, 2.0]));
        let forces: Vec<_> = (0..load.len())
            .filter(|i| load[*i] != 0.0)
            .map(|i| (i / 3, i % 3, load[i]))
            .collect();
        let quarter = -3.0 * 2.0 / 4.0;
        let expected = [(5, 1.0), (11, 1.0), (23, 2.0), (29, 2.0), (41, 1.0), (47, 1.0)];
        assert_eq!(forces, expected.map(|(node, sides)| (node, 2, sides * quarter)));

        let whole = Block {
            min: [0.0; 3].map(|x: f64| x - 100.0),
            max: [100.0; 3],
        };
        let total: f64 = on(vec![whole, whole]).iter().sum();
        assert!(
            (total + 3.0 * 2.0 * (2.5 * 2.0 + 2.5 * 4.0 + 2.0 * 4.0)).abs() < 1e-12,
            "{total}"
        );
    }

    #[test]
    fn the_last_zone_on_a_cell_counts() {
        let zone = |max, zone| Condition::Zone {
            blocks: place([10.0, 0.0, -2.0], [max, 1.0, 0.0]),
            zone,
        };
        let zones = conditions(&[zone(12.0, Zone::Solid), zone(10.75, Zone::Void)]).zones;
        assert_eq!(
            zones[..5],
            [Zone::Void, Zone::Void, Zone::Solid, Zone::Solid, Zone::Free]
        );
        assert!(zones[5..].iter().all(|z| *z == Zone::Free));
    }

    #[test]
    fn a_condition_that_reaches_nothing_is_refused() {
        let outside = || place([13.0, 0.0, 0.0], [14.0, 1.0, 1.0]);
        let inside = || place([10.1, 0.0, -2.0], [10.4, 2.0, 2.0]);
        let refusal = |condition| GRID.problem(MATERIAL, &[condition]).unwrap_err().to_string();
        let fixed = |blocks, components| Condition::Fixed { blocks, components };
        let nan = place([f64::NAN; 3], [f64::NAN; 3]);
        for (condition, name) in [
            (fixed(outside(), [true; 3]), "support"),
            (fixed(nan, [true; 3]), "support"),
            (fixed(place([10.0; 3], [10.0; 3]), [true; 3]), "support"),
            (fixed(place([10.0, 0.0, 0.0], [10.0, 0.0, 0.0]), [false; 3]), "support"),
            (
                Condition::Load {
                    blocks: inside(),
                    traction: [1.0; 3],
                },
                "load",
            ),
            (
                Condition::Zone {
                    blocks: outside(),
                    zone: Zone::Void,
                },
                "zone",
            ),
        ] {
            let message = refusal(condition);
            assert!(
                message.contains(name) && message.contains("reaches nothing"),
                "{message}"
            );
        }
    }

    #[test]
    fn parameters_out_of_range_are_refused() {
        let good = Parameters {
            volume_fraction: 0.5,
            penalty: 3.0,
            epsilon: 1e-6,
            filter_radius: 1.2,
            move_limit: 0.02,
            beta_interval: 50,
            beta_max: 128.0,
            max_iterations: 200,
            tolerance: 1e-5,
            max_compliance: None,
            max_displacement: None,
            max_stress: None,
            least_frequency: None,
            conservatism: None,
            bending_modes: false,
            solver_tolerance: None,
        };
        assert_eq!(good.check(), Ok(()));
        let refused = |change: fn(&mut Parameters)| {
            let mut p = good;
            change(&mut p);
            p.check().is_err()
        };
        assert!(refused(|p| p.volume_fraction = 1.1));
        assert!(refused(|p| p.penalty = 0.5));
        assert!(refused(|p| p.epsilon = 0.0));
        assert!(refused(|p| p.filter_radius = f64::NAN));
        assert!(refused(|p| p.move_limit = 0.0));
        assert!(refused(|p| p.beta_interval = 0));
        assert!(refused(|p| p.beta_max = f64::INFINITY));
        assert!(refused(|p| p.max_iterations = 0));
        assert!(refused(|p| p.tolerance = 0.0));
        assert!(refused(|p| p.solver_tolerance = Some(9e-11)));
        assert!(refused(|p| p.solver_tolerance = Some(1.1e-5)));
        assert!(refused(|p| p.solver_tolerance = Some(f64::NAN)));
    }
}
