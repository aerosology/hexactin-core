//! Mesh files: what all formats have in common, and the outer surface of the cells.

pub mod bdf;
pub mod inp;
pub mod msh;
pub mod vtk;
pub mod vtu;
pub mod write;

use crate::memory::{CHUNK, Table, number_of, push, room_for};
use crate::scan::{bad, number};
use crate::vector::{Vec3, add, cross, dot, scale, sub};
use crate::{Group, Members, Surface, Volume};
use topo_core::discretization::{CellKind, Mesh};
use topo_core::job::{Context, JobError, try_vec};

const NONE: u32 = u32::MAX;
/// Squared lengths that differ by this share are the same: coordinates may have single precision.
const AS_LONG: f64 = 1e-6;

/// The nodes of a triangle or a quadrilateral; a triangle has [`NONE`] at the end.
pub type Side = [u32; 4];

/// Each counterclockwise as seen from outside, in the order of Abaqus.
pub fn sides(kind: CellKind) -> &'static [&'static [usize]] {
    match kind {
        CellKind::Tetrahedron => &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]],
        CellKind::Pyramid => &[&[0, 3, 2, 1], &[0, 1, 4], &[1, 2, 4], &[2, 3, 4], &[3, 0, 4]],
        CellKind::Prism => &[&[0, 2, 1], &[3, 4, 5], &[0, 1, 4, 3], &[1, 2, 5, 4], &[2, 0, 3, 5]],
        CellKind::Hexahedron => &[
            &[0, 3, 2, 1],
            &[4, 5, 6, 7],
            &[0, 1, 5, 4],
            &[1, 2, 6, 5],
            &[2, 3, 7, 6],
            &[3, 0, 4, 7],
        ],
    }
}

fn mirror(nodes: &mut [u32]) {
    match nodes.len() {
        4 => nodes.swap(1, 2),
        5 => nodes.swap(1, 3),
        6 => {
            nodes.swap(1, 2);
            nodes.swap(4, 5);
        }
        _ => {
            nodes.swap(1, 3);
            nodes.swap(5, 7);
        }
    }
}

/// By its number of nodes and dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    Cell(CellKind),
    Triangle,
    Quadrilateral,
    Minor(usize),
}

impl Element {
    pub fn nodes(self) -> usize {
        match self {
            Self::Cell(kind) => kind.nodes(),
            Self::Triangle => 3,
            Self::Quadrilateral => 4,
            Self::Minor(n) => n,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Cell(u32),
    Side(u32),
    Nowhere,
}

/// Named members before it is known which sides lie on the surface.
#[derive(Default)]
pub struct RawGroup {
    pub name: String,
    pub cells: Vec<u32>,
    pub sides: Vec<u32>,
    pub nodes: Vec<u32>,
}

impl RawGroup {
    pub fn add(&mut self, place: Place) -> Result<(), JobError> {
        match place {
            Place::Cell(c) => push(&mut self.cells, c),
            Place::Side(s) => push(&mut self.sides, s),
            Place::Nowhere => Ok(()),
        }
    }
}

#[derive(Default)]
pub struct Raw {
    pub points: Vec<Vec3>,
    pub kinds: Vec<CellKind>,
    pub start: Vec<usize>,
    pub nodes: Vec<u32>,
    pub sides: Vec<Side>,
    pub groups: Vec<RawGroup>,
    by_name: Table<String>,
}

pub fn quadratic<T>(what: impl std::fmt::Display) -> Result<T, JobError> {
    bad(format!(
        "the mesh has cells with nodes between the corners ({what}); only linear cells can be computed, please export the mesh with first order"
    ))
}

impl Raw {
    /// `nodes` count from 0 and are checked here.
    pub fn add(&mut self, element: Element, nodes: &[u32]) -> Result<Place, JobError> {
        if let Some(n) = nodes.iter().find(|n| **n as usize >= self.points.len()) {
            return bad(format!(
                "an element uses node {n} (counted from 0), but the file has only {} nodes",
                self.points.len()
            ));
        }
        if self.kinds.len().max(self.sides.len()) >= NONE as usize / 6 {
            return bad("the mesh has too many cells");
        }
        Ok(match element {
            Element::Cell(kind) => {
                push(&mut self.start, self.nodes.len())?;
                push(&mut self.kinds, kind)?;
                for n in nodes {
                    push(&mut self.nodes, *n)?;
                }
                Place::Cell(self.kinds.len() as u32 - 1)
            }
            Element::Triangle | Element::Quadrilateral => {
                let mut side = [NONE; 4];
                side[..nodes.len()].copy_from_slice(nodes);
                push(&mut self.sides, side)?;
                Place::Side(self.sides.len() as u32 - 1)
            }
            Element::Minor(_) => Place::Nowhere,
        })
    }

    /// Side `side` of a cell, counted from 0, as an element of its own.
    pub fn add_side(&mut self, cell: u32, side: usize) -> Result<Option<u32>, JobError> {
        let Some(corners) = sides(self.kinds[cell as usize]).get(side) else {
            return Ok(None);
        };
        let start = self.start[cell as usize];
        let mut nodes = [NONE; 4];
        for (n, c) in nodes.iter_mut().zip(*corners) {
            *n = self.nodes[start + c];
        }
        push(&mut self.sides, nodes)?;
        Ok(Some(self.sides.len() as u32 - 1))
    }

    pub fn group(&mut self, name: &str) -> Result<&mut RawGroup, JobError> {
        let i = number_of(&mut self.by_name, name.to_string(), self.groups.len() as u32)? as usize;
        if i == self.groups.len() {
            let new = RawGroup {
                name: name.to_string(),
                ..RawGroup::default()
            };
            push(&mut self.groups, new)?;
        }
        Ok(&mut self.groups[i])
    }

    /// Checks the cells, turns those that a file wrote mirrored, and finds the outer surface.
    pub fn finish(self, cx: &Context<'_>) -> Result<(Surface, Volume), JobError> {
        let Self {
            points,
            kinds,
            start,
            mut nodes,
            sides: listed,
            groups: raw_groups,
            ..
        } = self;
        if kinds.is_empty() {
            return bad("the file has no tetrahedra, pyramids, prisms or hexahedra");
        }

        // Sorted, the two at the same place are neighbors.
        let mut all: Vec<(Side, u32, u8)> = room_for(kinds.iter().map(|k| sides(*k).len()).sum())?;
        for (c, (kind, start)) in kinds.iter().zip(&start).enumerate() {
            if c % CHUNK == 0 {
                cx.check_cancelled()?;
            }
            let cell = &mut nodes[*start..start + kind.nodes()];
            if (1..cell.len()).any(|i| cell[..i].contains(&cell[i])) {
                return bad(format!(
                    "cell {} of the file uses a node twice; please export prisms, pyramids and tetrahedra as what they are",
                    c + 1
                ));
            }
            let (volume, size) = measure(*kind, cell, &points);
            if volume.abs() <= 1e-12 * size * size * size {
                return bad(format!("cell {} of the file has no volume", c + 1));
            }
            if volume < 0.0 {
                mirror(cell);
            }
            for (s, corners) in sides(*kind).iter().enumerate() {
                all.push((key(&side_of(cell, corners)), c as u32, s as u8));
            }
        }
        cx.check_cancelled()?;
        all.sort_unstable();
        cx.check_cancelled()?;

        let nodes_of = |c: u32, s: u8| {
            let kind = kinds[c as usize];
            let start = start[c as usize];
            side_of(&nodes[start..start + kind.nodes()], sides(kind)[s as usize])
        };
        let mut outer: Vec<(u32, u8)> = Vec::new();
        for same in all.chunk_by(|a, b| a.0 == b.0) {
            match same {
                [(_, c, s)] => push(&mut outer, (*c, *s))?,
                [(_, c, s), (_, d, t)] if faces_other_way(&nodes_of(*c, *s), &nodes_of(*d, *t)) => {}
                [(_, c, _), (_, d, _), ..] => {
                    return bad(format!(
                        "cells {} and {} of the file overlap: both lie on the same side of the corners they share",
                        c + 1,
                        d + 1
                    ));
                }
                [] => {}
            }
        }
        drop(all);
        outer.sort_unstable();
        if outer.is_empty() {
            return bad("the mesh has no outer surface");
        }

        // In the order of the mesh.
        let mut point_of_node = try_vec(NONE, points.len())?;
        for (c, s) in &outer {
            for n in nodes_of(*c, *s).into_iter().filter(|n| *n != NONE) {
                point_of_node[n as usize] = 0;
            }
        }
        let mut node_of_point = Vec::new();
        for (n, point) in point_of_node.iter_mut().enumerate().filter(|(_, p)| **p == 0) {
            *point = node_of_point.len() as u32;
            push(&mut node_of_point, n as u32)?;
        }

        let mut surface = Surface::default();
        for n in &node_of_point {
            push(&mut surface.points, points[*n as usize])?;
        }
        let (mut cell_of_triangle, mut side_of_triangle) = (Vec::new(), Vec::new());
        let mut first_triangle: Vec<u32> = room_for(outer.len() + 1)?;
        let mut keys: Vec<(Side, u32)> = room_for(outer.len())?;
        for (i, (c, s)) in outer.iter().enumerate() {
            let side = nodes_of(*c, *s);
            keys.push((key(&side), i as u32));
            first_triangle.push(surface.triangles.len() as u32);
            let [p, q, r, t] = side.map(|n| if n == NONE { NONE } else { point_of_node[n as usize] });
            let halves: &[[u32; 3]] = if t == NONE {
                &[[p, q, r]]
            } else {
                // Along the shorter diagonal, so that a bent side folds as little as possible. Where both are equally
                // long, rounding must not decide.
                let across = |a: u32, b: u32| {
                    let d = sub(surface.points[a as usize], surface.points[b as usize]);
                    dot(d, d)
                };
                if across(q, t) < (1.0 - AS_LONG) * across(p, r) {
                    &[[p, q, t], [q, r, t]]
                } else {
                    &[[p, q, r], [p, r, t]]
                }
            };
            for half in halves {
                push(&mut surface.triangles, *half)?;
                push(&mut cell_of_triangle, *c)?;
                push(&mut side_of_triangle, i as u32)?;
            }
        }
        first_triangle.push(surface.triangles.len() as u32);
        keys.sort_unstable();
        cx.check_cancelled()?;

        let mut groups = Vec::new();
        for mut raw in raw_groups {
            let mut triangles = Vec::new();
            for s in &raw.sides {
                // Sides between two cells are not on the surface.
                if let Ok(at) = keys.binary_search_by_key(&key(&listed[*s as usize]), |k| k.0) {
                    let i = keys[at].1 as usize;
                    for t in first_triangle[i]..first_triangle[i + 1] {
                        push(&mut triangles, t)?;
                    }
                }
            }
            for list in [&mut raw.cells, &mut triangles, &mut raw.nodes] {
                list.sort_unstable();
                list.dedup();
            }
            for members in [
                Members::Cells(raw.cells),
                Members::Triangles(triangles),
                Members::Nodes(raw.nodes),
            ] {
                let (Members::Cells(list) | Members::Triangles(list) | Members::Nodes(list)) = &members;
                if !list.is_empty() {
                    let name = raw.name.clone();
                    push(&mut groups, Group { name, members })?;
                }
            }
        }
        let volume = Volume {
            mesh: Mesh { points, kinds, nodes },
            groups,
            node_of_point,
            cell_of_triangle,
            side_of_triangle,
        };
        Ok((surface, volume))
    }
}

pub fn side_of(cell: &[u32], corners: &[usize]) -> Side {
    let mut side = [NONE; 4];
    for (n, c) in side.iter_mut().zip(corners) {
        *n = cell[*c];
    }
    side
}

/// The same for all sides with these corners.
pub fn key(side: &Side) -> Side {
    let mut key = *side;
    key.sort_unstable();
    key
}

fn faces_other_way(a: &Side, b: &Side) -> bool {
    let n = if a[3] == NONE { 3 } else { 4 };
    let at = b.iter().position(|x| *x == a[0]).unwrap_or(0);
    (0..n).all(|i| a[i] == b[(at + n - i) % n])
}

/// The volume of a cell, negative if it is mirrored, and its size.
pub fn measure(kind: CellKind, cell: &[u32], points: &[Vec3]) -> (f64, f64) {
    let at = |c: usize| points[cell[c] as usize];
    let origin = at(0);
    let mut six = 0.0;
    for side in sides(kind) {
        let middle = scale(
            side.iter().fold([0.0; 3], |sum, c| add(sum, sub(at(*c), origin))),
            1.0 / side.len() as f64,
        );
        for (i, c) in side.iter().enumerate() {
            let (a, b) = (sub(at(*c), origin), sub(at(side[(i + 1) % side.len()]), origin));
            six += dot(middle, cross(a, b));
        }
    }
    let size = (1..cell.len()).fold(0.0, |m: f64, c| {
        let d = sub(at(c), origin);
        m.max(dot(d, d).sqrt())
    });
    (six / 6.0, size)
}

/// Numbers a file gives to its nodes or elements, which need not start at 1 nor be complete.
#[derive(Default)]
pub struct Labels(Table<u64>);

impl Labels {
    /// `what` names the thing in the error for a label that is there already.
    pub fn add(&mut self, label: u64, number: usize, what: &str) -> Result<(), JobError> {
        if number >= NONE as usize {
            return bad("the mesh has too many nodes or elements");
        }
        if number_of(&mut self.0, label, number as u32)? as usize == number {
            Ok(())
        } else {
            bad(format!("{what} {label} is there twice"))
        }
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// In no order.
    pub fn all(&self) -> impl Iterator<Item = u64> {
        self.0.keys().copied()
    }

    pub fn get(&self, label: u64) -> Option<u32> {
        self.0.get(&label).copied()
    }

    pub fn node(&self, label: u64) -> Result<u32, JobError> {
        match self.get(label) {
            Some(n) => Ok(n),
            None => bad(format!("an element uses node {label}, which the file does not have")),
        }
    }
}

/// By the numbers in the file, as some formats name nodes before they come.
#[derive(Default)]
pub struct Listed {
    pub labels: Labels,
    elements: Vec<(Element, u32, u32)>,
    nodes: Vec<u32>,
}

impl Listed {
    pub fn add(&mut self, element: Element, label: u32, nodes: &[u32], property: u32) -> Result<(), JobError> {
        push(&mut self.elements, (element, label, property))?;
        for n in nodes {
            push(&mut self.nodes, *n)?;
        }
        Ok(())
    }

    pub fn properties(&self) -> impl Iterator<Item = (u32, u32)> {
        self.elements.iter().map(|e| (e.1, e.2))
    }

    /// Adds the elements to `raw`, whose points are complete now; returns the place of each label.
    pub fn add_to(&self, raw: &mut Raw, cx: &Context<'_>) -> Result<Places, JobError> {
        let mut places = Places::default();
        let mut start = 0;
        for (i, (element, label, _)) in self.elements.iter().enumerate() {
            if i % CHUNK == 0 {
                cx.check_cancelled()?;
            }
            let mut nodes = [0; 8];
            let nodes = &mut nodes[..element.nodes()];
            for (n, label) in nodes.iter_mut().zip(&self.nodes[start..]) {
                *n = self.labels.node(u64::from(*label))?;
            }
            start += nodes.len();
            places.labels.add(u64::from(*label), i, "element")?;
            let place = raw.add(*element, nodes)?;
            push(&mut places.places, place)?;
        }
        Ok(places)
    }
}

#[derive(Default)]
pub struct Places {
    pub labels: Labels,
    places: Vec<Place>,
}

impl Places {
    pub fn get(&self, label: u32) -> Option<Place> {
        self.labels.get(u64::from(label)).map(|i| self.places[i as usize])
    }
}

/// Also as Fortran programs write it: 1.5D-3 and 1.5-3 are 0.0015.
pub fn real(field: &[u8]) -> Option<f64> {
    number(field).or_else(|| {
        let mut text = String::from_utf8(field.to_ascii_lowercase()).ok()?.replace('d', "e");
        if !text.contains('e') {
            let sign = text.rfind(['+', '-']).filter(|at| *at > 0)?;
            text.insert(sign, 'e');
        }
        text.parse().ok()
    })
}
