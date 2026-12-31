//! Which faces of a part are flat and which are round.

use crate::fitted::normalized;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use crate::{Faces, Surface};
use std::collections::BTreeMap;

#[derive(Clone)]
pub struct Plane {
    pub face: u32,
    pub normal: Vec3,
    /// Of its points along the normal.
    pub at: f64,
    pub area: f64,
}

#[derive(Clone)]
pub struct Cylinder {
    pub face: u32,
    pub axis: Vec3,
    pub center: Vec3,
    pub radius: f64,
    pub area: f64,
}

#[derive(Clone)]
pub struct Shapes {
    pub planes: Vec<Plane>,
    pub cylinders: Vec<Cylinder>,
    /// Faces narrower than a cell that are neither, such as chamfers and roundings; the mesh leaves them out.
    pub narrow: Vec<bool>,
    /// Of all faces: twice the area by the length of the rim
    pub widths: Vec<f64>,
    /// Why flat faces and cylinders are not enough for this part
    pub other: Option<String>,
}

/// Mean square of the part of the normals that may lie along a plane or a cylinder: slivers in a file with single
/// precision are up to 1e-3 off.
const SLIGHT: f64 = 3e-3;

/// How much of the surface may be left out.
const NARROW: f64 = 0.05;

/// Lengths of `surface` are in hundredths of its extent, those of `size` too.
pub fn shapes(surface: &Surface, faces: &Faces, size: f64) -> Shapes {
    let mut found = Shapes {
        planes: vec![],
        cylinders: vec![],
        narrow: vec![false; faces.areas.len()],
        widths: vec![0.0; faces.areas.len()],
        other: None,
    };
    let mut members = vec![vec![]; faces.areas.len()];
    for (triangle, face) in surface.triangles.iter().zip(&faces.of_triangle) {
        members[*face as usize].push(*triangle);
    }
    let corners = |t: &[u32; 3]| t.map(|p| surface.points[p as usize]);
    let doubled = |t: &[u32; 3]| {
        let [a, b, c] = corners(t);
        cross(sub(b, a), sub(c, a))
    };
    let areas: Vec<f64> = members
        .iter()
        .map(|m| m.iter().map(|t| length(doubled(t)) / 2.0).sum())
        .collect();
    let whole: f64 = areas.iter().sum();
    let tiny = |face: usize| areas[face] <= 1e-9 * whole;
    // How much of the normals lies along which axes, and their mean
    let normals: Vec<([f64; 3], [Vec3; 3], Vec3)> = members
        .iter()
        .enumerate()
        .map(|(face, triangles)| {
            let (mut spread, mut mean) = ([[0.0; 3]; 3], [0.0; 3]);
            for doubled in triangles
                .iter()
                .map(doubled)
                .filter(|d| length(*d) > 0.0 && !tiny(face))
            {
                mean = add(mean, doubled);
                for (r, row) in spread.iter_mut().enumerate() {
                    (0..3).for_each(|c| row[c] += doubled[r] * doubled[c] / (2.0 * length(doubled) * areas[face]));
                }
            }
            let (shares, axes) = main_axes(spread);
            (shares, axes, mean)
        })
        .collect();
    let is_flat = |face: usize| normals[face].0[1] < SLIGHT;
    let flat: Vec<Vec3> = (0..members.len())
        .filter(|f| !tiny(*f) && is_flat(*f))
        .map(|f| normalized(normals[f].2))
        .collect();
    for (face, triangles) in members.iter().enumerate() {
        if tiny(face) {
            found.narrow[face] = true;
            continue;
        }
        let (area, (shares, axes, mean)) = (areas[face], normals[face]);
        found.widths[face] = 2.0 * area / rim(triangles, surface);
        let mut points: Vec<u32> = triangles.as_flattened().to_vec();
        points.sort_unstable();
        points.dedup();
        let points: Vec<Vec3> = points.iter().map(|p| surface.points[*p as usize]).collect();
        if is_flat(face) {
            let normal = normalized(mean);
            let mut along: Vec<f64> = points.iter().map(|p| dot(*p, normal)).collect();
            along.sort_by(f64::total_cmp);
            found.planes.push(Plane {
                face: face as u32,
                normal,
                at: along[along.len() / 2],
                area,
            });
        } else if shares[0] < SLIGHT
            && let Some(cylinder) = round(&points, straightened(axes[0], &flat), area)
        {
            found.cylinders.push(Cylinder {
                face: face as u32,
                ..cylinder
            });
        } else if found.widths[face] < size {
            found.narrow[face] = true;
        } else {
            found.other = Some(format!(
                "a face with {:.0} % of the surface is neither flat nor a cylinder, and wider than a cell",
                100.0 * area / whole
            ));
        }
    }
    let narrow: f64 = areas
        .iter()
        .zip(&found.narrow)
        .filter(|(_, n)| **n)
        .map(|(a, _)| *a)
        .sum();
    if narrow > NARROW * whole {
        found.other = Some(format!(
            "cells of this size would leave out {:.0} % of the surface, faces that are neither flat nor cylinders",
            100.0 * narrow / whole
        ));
    }
    found
}

/// The flat sides of a cylinder in a file tell its axis only roughly, so a flat face that is nearly across or along it
/// decides.
fn straightened(axis: Vec3, flat: &[Vec3]) -> Vec3 {
    const NEARLY: f64 = 0.01;
    if let Some(normal) = flat.iter().find(|n| length(cross(axis, **n)) < NEARLY) {
        return *normal;
    }
    let along = |axis: Vec3, n: &Vec3| {
        let off = dot(axis, *n);
        if off.abs() < NEARLY {
            normalized(sub(axis, scale(*n, off)))
        } else {
            axis
        }
    };
    flat.iter().fold(axis, along)
}

/// Length of the edges that only one of the triangles has.
fn rim(triangles: &[[u32; 3]], surface: &Surface) -> f64 {
    let mut edges = BTreeMap::new();
    for t in triangles {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            *edges.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
        }
    }
    let long = |[a, b]: [u32; 2]| length(sub(surface.points[a as usize], surface.points[b as usize]));
    // An empty sum of the standard library is -0.
    let rim = edges.into_iter().filter(|(_, n)| *n == 1);
    rim.fold(0.0, |sum, (e, _)| sum + long(e))
}

/// The circle through the points as seen along `axis`, by least squares.
fn round(points: &[Vec3], axis: Vec3, area: f64) -> Option<Cylinder> {
    let middle = scale(
        points.iter().fold([0.0; 3], |s, p| add(s, *p)),
        1.0 / points.len() as f64,
    );
    let u = across(axis);
    let v = cross(axis, u);
    let flat = |p: &Vec3| {
        let d = sub(*p, middle);
        [dot(d, u), dot(d, v)]
    };
    // x² + y² = 2 a x + 2 b y + c; the sums of x and y are 0.
    let (mut xx, mut xy, mut yy, mut xs, mut ys, mut s) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for [x, y] in points.iter().map(flat) {
        let square = x * x + y * y;
        xx += x * x;
        xy += x * y;
        yy += y * y;
        xs += x * square;
        ys += y * square;
        s += square;
    }
    let determinant = xx * yy - xy * xy;
    if determinant <= 1e-9 * s * s {
        return None;
    }
    let a = (xs * yy - ys * xy) / (2.0 * determinant);
    let b = (ys * xx - xs * xy) / (2.0 * determinant);
    let radius = (s / points.len() as f64 + a * a + b * b).sqrt();
    let off = |p: &Vec3| {
        let [x, y] = flat(p);
        (((x - a) * (x - a) + (y - b) * (y - b)).sqrt() - radius).abs()
    };
    if points.iter().any(|p| off(p) > 0.02 * radius + 0.05) {
        return None;
    }
    let center = add(middle, add(scale(u, a), scale(v, b)));
    Some(Cylinder {
        face: 0,
        axis,
        center,
        radius,
        area,
    })
}

/// Some direction at a right angle.
pub fn across(axis: Vec3) -> Vec3 {
    let least = (0..3).fold(0, |m, d| if axis[d].abs() < axis[m].abs() { d } else { m });
    let mut other = [0.0; 3];
    other[least] = 1.0;
    normalized(sub(other, scale(axis, axis[least])))
}

/// Eigenvalues of a symmetric matrix from the smallest on, with their axes (Jacobi).
fn main_axes(mut a: [[f64; 3]; 3]) -> ([f64; 3], [Vec3; 3]) {
    let mut axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let sign = if theta < 0.0 { -1.0 } else { 1.0 };
            let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
            for d in 0..3 {
                (a[p][d], a[q][d]) = (c * a[p][d] - s * a[q][d], s * a[p][d] + c * a[q][d]);
                (axes[p][d], axes[q][d]) = (c * axes[p][d] - s * axes[q][d], s * axes[p][d] + c * axes[q][d]);
            }
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|i, j| a[*i][*i].total_cmp(&a[*j][*j]));
    (order.map(|i| a[i][i]), order.map(|i| normalized(axes[i])))
}
