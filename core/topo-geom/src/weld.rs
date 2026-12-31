//! Loose triangles to triangles with shared points.

use crate::Surface;
use crate::memory::{CHUNK, Table, number_of, numbered, push, room_for};
use crate::scan::bad;
use crate::vector::{Vec3, bounds, length, sub};
use topo_core::job::{Context, JobError, try_vec};

/// The width of the raster that decides which points are equal, as a share of the part's diagonal. Points closer than a
/// quarter of it along every axis always merge: about four steps of the 32-bit numbers in a binary STL.
const RASTER: f64 = 1e-6;

#[derive(Default)]
pub struct Welder {
    numbers: Table<[u64; 3]>,
    points: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
}

impl Welder {
    pub fn reserve(&mut self, triangles: usize) -> Result<(), JobError> {
        self.triangles = room_for(triangles)?;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.triangles.len()
    }

    pub fn add(&mut self, corners: [Vec3; 3]) -> Result<(), JobError> {
        let mut triangle = [0; 3];
        for (number, corner) in triangle.iter_mut().zip(corners) {
            // Adding 0 turns -0 into 0.
            let corner = corner.map(|x| x + 0.0);
            let new = self.points.len();
            if new == u32::MAX as usize {
                return bad("the file has too many points");
            }
            *number = number_of(&mut self.numbers, corner.map(f64::to_bits), new as u32)?;
            if *number as usize == new {
                push(&mut self.points, corner)?;
            }
        }
        push(&mut self.triangles, triangle)
    }

    /// Merges points that are equal up to rounding and drops the triangles this leaves without three corners; returns
    /// how many. That never opens the surface: the two sides left of such a triangle are the same edge.
    ///
    /// Which points merge does not depend on their order. Of each group the point with the smallest coordinates stays.
    ///
    /// `tags` has one value per triangle or none at all; those of dropped triangles go.
    pub fn finish(self, tags: &mut Vec<u32>, cx: &Context<'_>) -> Result<(Surface, usize), JobError> {
        let Self {
            numbers,
            points,
            triangles,
        } = self;
        drop(numbers);
        if triangles.is_empty() {
            return bad("the file has no triangles");
        }
        let (min, max) = bounds(&points);
        let raster = RASTER * length(sub(max, min));
        if raster < 1e-60 {
            return bad("all points of the file lie in one place");
        }

        // Two points closer than raster / 4 along each axis are separated by at most one of four shifted rasters per
        // axis, so in one of the four they share a cell.
        let mut group = numbered(points.len())?;
        for shift in [0.0, 0.25, 0.5, 0.75] {
            let mut cells = Table::default();
            for (i, p) in points.iter().enumerate() {
                if i % CHUNK == 0 {
                    cx.check_cancelled()?;
                }
                let cell = [0, 1, 2].map(|d| ((p[d] - min[d]) / raster + shift) as u32);
                let first = number_of(&mut cells, cell, i as u32)?;
                join(&mut group, first, i as u32);
            }
        }
        let mut best = numbered(points.len())?;
        for i in 0..points.len() as u32 {
            let r = root(&mut group, i) as usize;
            if points[i as usize] < points[best[r] as usize] {
                best[r] = i;
            }
        }

        let mut surface = Surface {
            points: room_for(points.len())?,
            triangles: room_for(triangles.len())?,
        };
        let mut new_number = try_vec(u32::MAX, points.len())?;
        for (i, old) in triangles.iter().enumerate() {
            if i % CHUNK == 0 {
                cx.check_cancelled()?;
            }
            let t = old.map(|i| root(&mut group, i));
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                continue;
            }
            let t = t.map(|r| {
                let number = &mut new_number[r as usize];
                if *number == u32::MAX {
                    *number = surface.points.len() as u32;
                    surface.points.push(points[best[r as usize] as usize]);
                }
                *number
            });
            if let Some(tag) = tags.get(i).copied() {
                tags[surface.triangles.len()] = tag;
            }
            surface.triangles.push(t);
        }
        tags.truncate(surface.triangles.len());
        if surface.triangles.is_empty() {
            return bad("no triangle of the file has an area");
        }
        let dropped = triangles.len() - surface.triangles.len();
        Ok((surface, dropped))
    }
}

pub fn root(group: &mut [u32], mut i: u32) -> u32 {
    while group[i as usize] != i {
        let next = group[group[i as usize] as usize];
        group[i as usize] = next;
        i = next;
    }
    i
}

pub fn join(group: &mut [u32], a: u32, b: u32) {
    let (a, b) = (root(group, a), root(group, b));
    group[a.max(b) as usize] = a.min(b);
}

#[cfg(test)]
mod tests {
    use super::*;
    use topo_core::job::CancelWord;
    use topo_core::pool::Pool;

    static POOL: Pool = Pool::new();
    static CANCEL: CancelWord = CancelWord::new();
    const CX: Context = Context {
        pool: &POOL,
        cancel: &CANCEL,
        id: 1,
    };

    /// `move_by` shifts every written corner a little differently.
    fn tetrahedron(size: f64, move_by: f64) -> Welder {
        let p = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut welder = Welder::default();
        for (t, corners) in [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]].into_iter().enumerate() {
            let written = corners.map(|c| p[c].map(|x| (x + move_by * t as f64) * size));
            welder.add(written).unwrap();
        }
        welder
    }

    #[test]
    fn points_equal_up_to_rounding_merge_in_every_unit() {
        for size in [1e-6, 1.0, 1e9] {
            let (surface, dropped) = tetrahedron(size, 1e-7).finish(&mut Vec::new(), &CX).unwrap();
            assert_eq!((surface.points.len(), surface.triangles.len(), dropped), (4, 4, 0));
            assert_eq!(surface.points[0], [0.0; 3], "the smallest of the merged points stays");
            let (surface, _) = tetrahedron(size, 1e-5).finish(&mut Vec::new(), &CX).unwrap();
            assert_eq!(surface.points.len(), 12, "points a hundred times farther apart stay");
        }
    }

    #[test]
    fn close_points_merge_wherever_they_lie() {
        // Three hundred pairs, a fifth of the raster apart along every axis.
        let mut welder = Welder::default();
        let d = 0.2 * RASTER;
        for i in 0..300 {
            let x = f64::from(i) / 300.0;
            for p in [[x, x, x], [x + d, x - d, x + d]] {
                welder.add([p, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]).unwrap();
            }
        }
        assert_eq!(welder.finish(&mut Vec::new(), &CX).unwrap().0.points.len(), 302);
    }

    #[test]
    fn minus_zero_is_zero() {
        let mut welder = Welder::default();
        welder.add([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).unwrap();
        welder.add([[-0.0; 3], [1.0, -0.0, 0.0], [0.0, 0.0, 1.0]]).unwrap();
        assert_eq!(welder.points.len(), 4);
    }

    #[test]
    fn a_triangle_whose_corners_fall_together_is_dropped() {
        let mut welder = tetrahedron(1.0, 0.0);
        welder.add([[0.0; 3], [1e-9, 0.0, 0.0], [0.0, 1.0, 0.0]]).unwrap();
        let (surface, dropped) = welder.finish(&mut Vec::new(), &CX).unwrap();
        assert_eq!((surface.triangles.len(), dropped), (4, 1));
    }

    #[test]
    fn a_file_without_any_area_is_refused() {
        let mut welder = Welder::default();
        assert!(Welder::default().finish(&mut Vec::new(), &CX).is_err());
        welder.add([[1.0; 3]; 3]).unwrap();
        assert!(welder.finish(&mut Vec::new(), &CX).is_err());
    }
}
