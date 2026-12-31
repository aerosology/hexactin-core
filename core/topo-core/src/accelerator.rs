//! What a graphics card takes over from the solver for cubes: conjugate gradients with the multigrid cycle, in single
//! precision. The processor measures what is left in double precision and asks again, so the solution is as exact as
//! without a graphics card, but not the same bit for bit.

/// One level of the multigrid method, in the padded numbering of its nodes.
pub struct Grid<'a> {
    pub cells: [usize; 3],
    pub row: usize,
    pub len: usize,
    /// Which directions the next level halves.
    pub halved: [bool; 3],
    /// It gets two steps of conjugate gradients in each cycle, with the cycle below as their preconditioner.
    pub twice: bool,
    /// Empty on the finest level.
    pub matrix: &'a [f32],
    pub inverse: &'a [f32],
    /// Per step of the smoother: how much of the last step it keeps, and how much of the new one it adds.
    pub steps: [[f64; 2]; 2],
}

/// What the stiffness at the Gauss points is, beside ε + (1 - ε) ρ³ with the density of the nodes. The values lie in eight
/// rows per row of cells, one per Gauss point, each as long as the cells along x rounded up to eight.
pub enum Weights<'a> {
    None,
    /// The shares of the eighths of each cell in the part, which weigh it.
    Shares(&'a [f32]),
    /// The stiffness itself, in place of it.
    Stiffness(&'a [f32]),
}

pub struct System<'a> {
    pub size: [f64; 3],
    pub poisson: f64,
    pub epsilon: f64,
    pub density: &'a [f32],
    pub weights: Weights<'a>,
    /// The cells with springs at their corners or over a face, each once, numbered along x, then y, then z.
    pub sprung: &'a [u32],
    /// For each of them and for x, y and z the forces at its eight corners by their displacements: 8 × 8 numbers, a row
    /// per force.
    pub springs: &'a [f32],
    /// Per node a bit for each fixed component.
    pub fixed: &'a [u32],
    pub grids: Vec<Grid<'a>>,
    /// The inverse of the coarsest matrix: three rows per node, x first, without padding.
    pub direct: &'a [f32],
}

pub struct Answer {
    /// Length of the preconditioned residual at the start.
    pub length: f64,
    /// 0 if that was below the goal already.
    pub iterations: usize,
}

pub trait Accelerator {
    /// False if it cannot take this system.
    fn set(&mut self, system: &System<'_>) -> bool;

    /// Starts from 0 and writes an approximate solution for `r` to `x`, once the preconditioned residual is below `goal`
    /// or below `reduction` times its first length. `None` if the device fails.
    fn solve(&mut self, r: &[Vec<f32>; 3], x: &mut [Vec<f32>; 3], goal: f64, reduction: f64) -> Option<Answer>;
}
