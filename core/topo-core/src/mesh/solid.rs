//! What of a free mesh is solid where the density exceeds a level: the volume around each node.

use super::Free;
use super::cells::by_kind;
use crate::bodies::{Bodies, around};
use crate::discretization::Volumes;
use crate::faces::{Face, Layers};
use crate::job::{JobError, try_collect, try_vec};
use crate::math::powi;

/// For each place the directions in which a support or a spring holds it
pub fn supported(
    fixed: &[[bool; 3]],
    springs: &[(u32, [f64; 3])],
    faces: &[Face<f64>],
    layers: &Layers,
) -> Result<Vec<[bool; 3]>, JobError> {
    let mut all = try_collect(fixed.iter().copied())?;
    let mut add = |place: u32, along: [bool; 3]| (0..3).for_each(|c| all[place as usize][c] |= along[c]);
    for (place, springs) in springs {
        add(*place, springs.map(|k| k > 0.0));
    }
    for (face, along) in faces.iter().zip(layers.directions()) {
        face.nodes.iter().for_each(|place| add(*place, along));
    }
    Ok(all)
}

/// Of the bodies that join a node with a `load` with a support, or without one of those that are held along x, y and z, so that they can
/// carry themselves
pub fn volumes(on: &Free, physical: &[f64], level: f64, load: Option<&[f64]>) -> Result<Volumes, JobError> {
    let mesh = &on.mesh;
    let density = |place: u32| physical[mesh.node[place as usize] as usize];
    let solid = |cell: usize| mesh.corners(cell).iter().filter(|place| density(**place) > level);
    let mut bodies = Bodies::new(mesh.node.len())?;
    for cell in 0..mesh.cells() {
        let mut solid = solid(cell);
        if let Some(first) = solid.next() {
            solid.for_each(|other| bodies.join(*first as usize, *other as usize));
        }
    }
    let mut held = try_vec([false; 3], mesh.node.len())?;
    for cell in 0..mesh.cells() {
        if let Some(first) = solid(cell).next() {
            let body = &mut held[bodies.root(*first as usize)];
            for place in mesh.corners(cell) {
                (0..3).for_each(|c| body[c] |= on.supported[*place as usize][c]);
            }
        }
    }
    // Beyond a plane of symmetry a body goes on, with the images of its supports; twice, as there may be several planes.
    for _ in 0..2 {
        for (place, images) in on
            .supports
            .planes
            .images
            .iter()
            .filter(|(place, _)| density(*place) > level)
        {
            let body = &mut held[bodies.root(*place as usize)];
            for image in images {
                let there = image.turn.along_axes(*body);
                (0..3).for_each(|c| body[c] |= there[c]);
            }
        }
    }
    let mut loaded = try_vec(load.is_none(), mesh.node.len())?;
    for cell in 0..mesh.cells() {
        if let Some((load, first)) = load.zip(solid(cell).next()) {
            let acts = |place: &u32| load[3 * mesh.node[*place as usize] as usize..][..3] != [0.0; 3];
            loaded[bodies.root(*first as usize)] |= mesh.corners(cell).iter().any(acts);
        }
    }
    // What is fixed all over, as in a plane problem, holds no body.
    let everywhere: [bool; 3] = std::array::from_fn(|c| on.supported.iter().all(|along| along[c]));
    let mut volumes = Volumes {
        of_nodes: try_vec(0.0, physical.len())?,
        in_cells: vec![],
        idle: try_vec(false, physical.len())?,
    };
    let node = |place: u32| mesh.node[place as usize] as usize;
    let whole = powi(mesh.length, 3);
    for cell in 0..mesh.cells() {
        let counts = |body: usize| {
            let held = held[body];
            match load {
                Some(_) => loaded[body] && (0..3).any(|c| held[c] && !everywhere[c]),
                None => held == [true; 3],
            }
        };
        let Some(first) = solid(cell).next() else {
            continue;
        };
        if !counts(bodies.root(*first as usize)) {
            solid(cell).for_each(|place| volumes.idle[node(*place)] = true);
            continue;
        }
        let corners = mesh.corners(cell);
        by_kind!(on.shapes, mesh.kinds[cell], |shape| {
            shape.solid(&mesh.points, corners, density, level, |a, volume| {
                volumes.of_nodes[node(corners[a])] += whole * volume;
            })
        });
    }
    Ok(volumes)
}

pub fn around_bodies(
    on: &Free,
    physical: &[f64],
    level: f64,
    at: &dyn Fn(usize) -> bool,
) -> Result<Vec<bool>, JobError> {
    let mesh = &on.mesh;
    let nodes = |cell: usize| {
        mesh.corners(cell)
            .iter()
            .map(|place| mesh.node[*place as usize] as usize)
    };
    around(physical, level, (0..mesh.cells()).map(nodes), at)
}
