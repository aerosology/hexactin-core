//! Springs over faces, [`FaceSpring`](crate::problem::FaceSpring): they hold the displacement of a face that crosses
//! the cells, not that of the nodes.

use crate::discretization::{LOOSE, range_of, stiffness_above};
use crate::job::{JobError, room_for, try_collect};
use crate::math;
use crate::problem::{FaceSpring, Parameters, Problem};
use std::ops::{AddAssign, Mul};

/// Thickness of the layer of material in series with a spring, as a part of an edge; see
/// [`FaceSpring::stiffness`](crate::problem::FaceSpring::stiffness).
const LAYER: f64 = 0.1;

#[derive(Clone)]
pub struct Face<T> {
    pub cell: [usize; 3],
    /// The corners of the cell as places. Where it has fewer than eight, any place stands for the rest.
    pub nodes: [u32; 8],
    /// ∫ Nᵢ Nⱼ over the piece, by the edge of the cell and the unit of length.
    pub shape: [[T; 8]; 8],
    /// Along x, y and z, for the present density.
    pub stiffness: [T; 3],
}

impl<T: Copy + Default + AddAssign + Mul<Output = T>> Face<T> {
    pub fn add_forces(&self, u: &[Vec<T>; 3], f: &mut [Vec<T>; 3]) {
        for ((f, u), stiffness) in f.iter_mut().zip(u).zip(self.stiffness) {
            for (node, force) in self.nodes.into_iter().zip(self.times(|n| u[n])) {
                f[node as usize] += stiffness * force;
            }
        }
    }

    fn times(&self, value: impl Fn(usize) -> T) -> [T; 8] {
        let mut sums = [T::default(); 8];
        for (row, node) in self.shape.iter().zip(self.nodes) {
            let value = value(node as usize);
            for (sum, x) in sums.iter_mut().zip(row) {
                *sum += *x * value;
            }
        }
        sums
    }
}

impl Face<f64> {
    pub fn single(&self) -> Face<f32> {
        Face {
            cell: self.cell,
            nodes: self.nodes,
            shape: self.shape.map(|row| row.map(|x| x as f32)),
            stiffness: self.stiffness.map(|k| k as f32),
        }
    }

    /// The product of two displacements for a stiffness of 1, per direction. `u` and `v` give a component at a place.
    fn energies(&self, u: impl Fn(usize, usize) -> f64, v: impl Fn(usize, usize) -> f64) -> [f64; 3] {
        std::array::from_fn(|c| {
            let forces = self.times(|n| v(c, n));
            self.nodes.iter().zip(forces).map(|(n, f)| u(c, *n as usize) * f).sum()
        })
    }

    /// The force with which the part pushes along `push` on a contact with these stiffnesses. `u` gives a component at
    /// a corner of the cell.
    fn force(&self, stiffness: [(f64, f64); 3], push: [f64; 3], u: impl Fn(usize, usize) -> f64) -> f64 {
        let along = |c: usize| {
            let sums = self.shape.iter().enumerate();
            sums.map(|(corner, row)| row.iter().sum::<f64>() * u(c, corner))
                .sum::<f64>()
        };
        let force = |c: usize| {
            if push[c] == 0.0 {
                0.0
            } else {
                push[c] * stiffness[c].0 * along(c)
            }
        };
        force(0) + force(1) + force(2)
    }
}

/// 1/k = 1/spring + 1/material for k = share · material; written so that a spring of 0 or infinity needs no case of its
/// own.
fn share_of(spring: f64, material: f64) -> f64 {
    1.0 / (1.0 + material / spring)
}

/// How much of the piece is solid; `weights` are the shares of the corners in the mean density on it.
fn solid_on(level: f64, mean: f64, weights: &[f64; 8], density: impl Fn(usize) -> f64) -> f64 {
    let on_face = (0..8).filter(|corner| weights[*corner] > 0.0);
    stiffness_above(level, mean, range_of(on_face.map(density)))
}

/// The forces with which a spring on a face of the [solid part](crate::opt::Optimization::solid) pulls at the corners of
/// its cell, with their densities and displacements there. `edge` is the longest one of a cube, or that of a cube as large
/// as the cell of a free mesh.
pub fn pull_on_solid(
    spring: &FaceSpring,
    young: f64,
    edge: f64,
    level: f64,
    density: [f64; 8],
    u: [[f64; 3]; 8],
) -> [[f64; 3]; 8] {
    let matrix = spring.matrix();
    let area: f64 = matrix.as_flattened().iter().sum();
    let weights = matrix.map(|row| row.iter().sum::<f64>() / area);
    let mean: f64 = weights.iter().zip(density).map(|(w, rho)| w * rho).sum();
    let material = solid_on(level, mean, &weights, |corner| density[corner]) / LAYER;
    let stiffness = spring
        .stiffness
        .map(|k| material * share_of(k * edge / young, material) * young / edge);
    matrix.map(|row| {
        std::array::from_fn(|c| {
            let moved: f64 = row.iter().zip(&u).map(|(x, u)| x * u[c]).sum();
            -stiffness[c] * moved
        })
    })
}

struct Layer {
    /// By E / longest edge; may be infinite.
    springs: [f64; 3],
    /// The share of each corner in the mean density on the piece.
    weights: [f64; 8],
    /// False for a contact that the part leaves.
    holds: bool,
}

/// Of all faces of a problem; the contacts come last.
pub struct Layers {
    layers: Vec<Layer>,
    pushes: Vec<[f64; 3]>,
    penalty: f64,
    epsilon: f64,
    /// Solid where the density exceeds this, void elsewhere.
    pub solid_above: Option<f64>,
}

impl Layers {
    /// K without a unit is K by Young's modulus and `unit`.
    pub fn new(
        problem: &Problem,
        parameters: &Parameters,
        unit: f64,
        place: impl Fn(usize) -> Place,
    ) -> Result<(Self, Vec<Face<f64>>), JobError> {
        let springs = || {
            problem
                .face_springs
                .iter()
                .chain(problem.contacts.iter().map(|c| &c.spring))
        };
        let count = problem.face_springs.len() + problem.contacts.len();
        let (mut faces, mut layers) = (room_for(count)?, room_for(count)?);
        for spring in springs() {
            let Place { cell, nodes, edge } = place(spring.cell);
            let shape = spring.matrix().map(|row| row.map(|x| x / (edge * unit)));
            let area: f64 = shape.iter().flatten().sum();
            layers.push(Layer {
                springs: spring.stiffness.map(|k| k * edge / problem.material.young),
                weights: shape.map(|row| row.iter().sum::<f64>() / area),
                holds: true,
            });
            faces.push(Face {
                cell,
                nodes,
                shape,
                stiffness: [0.0; 3],
            });
        }
        let layers = Self {
            layers,
            pushes: try_collect(problem.contacts.iter().map(|c| c.push))?,
            penalty: parameters.penalty,
            epsilon: parameters.epsilon,
            solid_above: None,
        };
        Ok((layers, faces))
    }

    /// Per direction, with its derivative with respect to the mean density.
    fn stiffness(&self, layer: &Layer, nodes: &[u32; 8], density: &[f64]) -> [(f64, f64); 3] {
        let share = if layer.holds { 1.0 } else { LOOSE };
        self.when_holding(layer, nodes, density)
            .map(|(k, slope)| (share * k, share * slope))
    }

    fn when_holding(&self, layer: &Layer, nodes: &[u32; 8], density: &[f64]) -> [(f64, f64); 3] {
        let Self { penalty, epsilon, .. } = *self;
        let mean: f64 = nodes
            .iter()
            .zip(layer.weights)
            .map(|(n, w)| w * density[*n as usize])
            .sum();
        let mean = if mean > 0.0 { mean } else { 0.0 };
        let material = match self.solid_above {
            Some(level) => solid_on(level, mean, &layer.weights, |corner| density[nodes[corner] as usize]),
            None => epsilon + (1.0 - epsilon) * math::pow(mean, penalty),
        } / LAYER;
        let slope = (1.0 - epsilon) * penalty * math::pow(mean, penalty - 1.0) / LAYER;
        layer.springs.map(|spring| {
            let share = share_of(spring, material);
            (material * share, slope * share * share)
        })
    }

    /// In which directions each face has springs, contacts included
    pub fn directions(&self) -> impl Iterator<Item = [bool; 3]> {
        self.layers.iter().map(|layer| layer.springs.map(|k| k > 0.0))
    }

    pub fn update(&self, faces: &mut [Face<f64>], density: &[f64]) {
        for (face, layer) in faces.iter_mut().zip(&self.layers) {
            let stiffness = self.stiffness(layer, &face.nodes, density);
            face.stiffness = stiffness.map(|(stiffness, _)| stiffness);
        }
    }

    pub fn set_contact(&mut self, holds: &[bool]) {
        let first = self.layers.len() - self.pushes.len();
        for (layer, holds) in self.layers[first..].iter_mut().zip(holds) {
            layer.holds = *holds;
        }
    }

    /// See [`Discretization::contact_forces`](crate::discretization::Discretization::contact_forces). `unit` is E by
    /// the unit of length, `u` gives a component at a corner of the cell of a face.
    pub fn contact_forces(
        &self,
        faces: &[Face<f64>],
        density: &[f64],
        unit: f64,
        u: impl Fn(&Face<f64>, usize, usize) -> f64,
    ) -> Result<Vec<f64>, JobError> {
        let first = self.layers.len() - self.pushes.len();
        let mut forces = room_for(self.pushes.len())?;
        for ((face, layer), push) in faces[first..].iter().zip(&self.layers[first..]).zip(&self.pushes) {
            let stiffness = self.when_holding(layer, &face.nodes, density);
            forces.push(unit * face.force(stiffness, *push, |c, corner| u(face, c, corner)));
        }
        Ok(forces)
    }

    /// Adds uᵀ K v of the faces to `energy` and hands `weight` times its derivative with respect to the density at each
    /// place to `add`. `u` and `v` give a component at a place.
    pub fn add_energy(
        &self,
        faces: &[Face<f64>],
        density: &[f64],
        weight: f64,
        [u, v]: [&dyn Fn(usize, usize) -> f64; 2],
        energy: &mut f64,
        mut add: impl FnMut(usize, f64),
    ) {
        for (face, layer) in faces.iter().zip(&self.layers) {
            let mut by_mean = 0.0;
            let stiffness = self.stiffness(layer, &face.nodes, density);
            for ((stiffness, slope), product) in stiffness.into_iter().zip(face.energies(u, v)) {
                *energy += stiffness * product;
                by_mean += slope * product;
            }
            for (node, share) in face.nodes.iter().zip(layer.weights) {
                add(*node as usize, weight * by_mean * share);
            }
        }
    }
}

pub struct Place {
    pub cell: [usize; 3],
    /// As in [`Face::nodes`].
    pub nodes: [u32; 8],
    /// Of its edges, for the thickness of the layer.
    pub edge: f64,
}
