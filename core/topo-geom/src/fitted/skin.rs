//! The faces of a part, asked for the closest place on one of them.

use super::{corners, normalized};
use crate::place::tree::Tree;
use crate::place::zone::closest;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::{Faces, Surface};
use std::cell::Cell;
use std::collections::BTreeMap;
use topo_core::job::{Context, JobError};
use topo_core::pool::Parts;

pub struct Skin<'a> {
    surface: &'a Surface,
    /// None for faces the mesh leaves out
    faces: Vec<Option<Face>>,
    normals: Vec<Vec3>,
    /// At the corners of each triangle, over its face; for triangles wider than half a cell the triangle's own.
    rounded: Vec<[Vec3; 3]>,
    size: f64,
}

struct Face {
    triangles: Vec<u32>,
    tree: Tree,
    around: (Vec3, Vec3),
}

#[derive(Clone, Copy)]
pub struct Question {
    pub place: Vec3,
    pub face: u32,
    /// Triangles that face another way count as farther away. Zero: only the distance counts.
    pub normal: Vec3,
}

#[derive(Clone, Copy, Default)]
pub struct Answer {
    pub place: Vec3,
    pub normal: Vec3,
    pub off: f64,
}

impl<'a> Skin<'a> {
    pub fn new(
        surface: &'a Surface,
        faces: &Faces,
        narrow: &[bool],
        size: f64,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let count = surface.triangles.len();
        let doubled: Vec<Vec3> = (0..count as u32)
            .map(|t| {
                let [a, b, c] = corners(surface, t);
                cross(sub(b, a), sub(c, a))
            })
            .collect();
        let mut around: BTreeMap<(u32, u32), Vec3> = BTreeMap::new();
        for (t, triangle) in surface.triangles.iter().enumerate() {
            for p in triangle {
                let sum = around.entry((faces.of_triangle[t], *p)).or_default();
                *sum = add(*sum, doubled[t]);
            }
        }
        let normal = |d: Vec3| if length(d) > 0.0 { normalized(d) } else { d };
        let rounded = (0..count).map(|t| {
            let at = corners(surface, t as u32);
            let longest = (0..3).map(|i| length(sub(at[i], at[(i + 1) % 3]))).fold(0.0, f64::max);
            if length(doubled[t]) > 0.5 * size * longest {
                [normal(doubled[t]); 3]
            } else {
                surface.triangles[t].map(|p| normal(around[&(faces.of_triangle[t], p)]))
            }
        });
        let rounded = rounded.collect();
        let mut members = vec![vec![]; narrow.len()];
        for (t, face) in faces.of_triangle.iter().enumerate() {
            if length(doubled[t]) > 0.0 {
                members[*face as usize].push(t as u32);
            }
        }
        let faces = members.into_iter().zip(narrow).map(|(triangles, narrow)| {
            if *narrow || triangles.is_empty() {
                return Ok(None);
            }
            let all: Vec<Vec3> = triangles.iter().flat_map(|t| corners(surface, *t)).collect();
            Ok(Some(Face {
                tree: Tree::new(triangles.len(), &|i| corners(surface, triangles[i as usize]), cx)?,
                triangles,
                around: bounds(&all),
            }))
        });
        Ok(Self {
            surface,
            faces: faces.collect::<Result<_, JobError>>()?,
            normals: doubled.into_iter().map(normal).collect(),
            rounded,
            size,
        })
    }

    /// Faces that may be within `limit` of the point.
    pub fn near(&self, p: Vec3, limit: f64) -> impl Iterator<Item = u32> {
        self.faces.iter().enumerate().filter_map(move |(f, face)| {
            let (min, max) = face.as_ref()?.around;
            let off = [0, 1, 2].map(|d| (min[d] - p[d]).max(p[d] - max[d]).max(0.0));
            (length(off) <= limit).then_some(f as u32)
        })
    }

    pub fn answer(&self, q: Question) -> Answer {
        let Some(face) = &self.faces[q.face as usize] else {
            return Answer::default();
        };
        let turned = dot(q.normal, q.normal) > 0.0;
        let best = Cell::new((f64::INFINITY, u32::MAX, 0.0, [0.0; 3]));
        face.tree.nearest(q.place, &|i| {
            let t = face.triangles[i as usize];
            let (off, weights) = closest(q.place, corners(self.surface, t));
            let mut far = off;
            if turned {
                let away = 2.0 * (1.0 - dot(self.normals[t as usize], q.normal)).max(0.0);
                far = (off * off + self.size * self.size * away).sqrt();
            }
            if (far, t) < (best.get().0, best.get().1) {
                best.set((far, t, off, weights));
            }
            far
        });
        let (_, t, off, weights) = best.get();
        let mix = |at: [Vec3; 3]| (0..3).fold([0.0; 3], |sum, i| add(sum, scale(at[i], weights[i])));
        let normal = mix(self.rounded[t as usize]);
        Answer {
            place: mix(corners(self.surface, t)),
            normal: if length(normal) > 0.1 {
                normalized(normal)
            } else {
                self.normals[t as usize]
            },
            off,
        }
    }

    pub fn ask(&self, questions: &[Question], cx: &Context<'_>) -> Vec<Answer> {
        let mut answers = vec![Answer::default(); questions.len()];
        let parts = Parts::new(&mut answers);
        cx.pool.run(questions.len(), 32, &|i| {
            // SAFETY: every item has its own element.
            unsafe { parts.part(i, 1)[0] = self.answer(questions[i]) };
        });
        answers
    }
}
