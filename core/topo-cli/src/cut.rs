//! Cuts a result with the part, for its recalculation. The twin of `module/src/result-mesh.ts`: both have to give the same surface, and
//! `module/test/command-line.test.ts` compares them.

use crate::pockets::{Pocket, pocket_in};
use manifold3d::{CsgError, Manifold, MeshGL64, MeshGL64Options, reserve_ids};
use std::collections::{HashMap, HashSet};
use topo_geom::Surface;

pub type Vec3 = [f64; 3];

/// Triangles that hang together, by their numbers.
#[derive(Clone)]
pub struct Body {
    /// The outer one, then the hollows.
    pub shells: Vec<Vec<usize>>,
    pub volume: f64,
}

/// Triangles of the part that decide which bodies are kept.
#[derive(Default)]
pub struct Faces {
    /// Without any every body is kept.
    pub held: HashSet<u32>,
    pub loaded: HashSet<u32>,
    /// Of each output
    pub moved: Vec<HashSet<u32>>,
}

pub struct Cut {
    pub surface: Surface,
    pub kept: Vec<Body>,
    /// Whether the kept bodies join the loads with the supports.
    pub joined: bool,
}

pub fn minus(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Rounds as `Math.hypot` does in a browser, where the last digit can decide between two directions.
pub fn length(a: Vec3) -> f64 {
    let most = a.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
    if most == 0.0 {
        return 0.0;
    }
    let (mut sum, mut lost) = (0.0, 0.0);
    for x in a {
        let share = x.abs() / most;
        let own = share * share - lost;
        let next = sum + own;
        lost = (next - sum) - own;
        sum = next;
    }
    f64::sqrt(sum) * most
}

fn corners(surface: &Surface, t: usize) -> [Vec3; 3] {
    surface.triangles[t].map(|p| surface.points[p as usize])
}

/// The first of what hangs together.
pub fn root(first: &mut [usize], mut at: usize) -> usize {
    while first[at] != at {
        first[at] = first[first[at]];
        at = first[at];
    }
    at
}

/// In the order of their first triangles.
fn shells_of(surface: &Surface) -> Vec<Vec<usize>> {
    let mut first: Vec<usize> = (0..surface.points.len()).collect();
    for [a, b, c] in &surface.triangles {
        for other in [b, c] {
            let (r, s) = (root(&mut first, *a as usize), root(&mut first, *other as usize));
            first[r.max(s)] = r.min(s);
        }
    }
    let mut numbers = HashMap::new();
    let mut shells: Vec<Vec<usize>> = vec![];
    for (t, [a, ..]) in surface.triangles.iter().enumerate() {
        let number = *numbers.entry(root(&mut first, *a as usize)).or_insert(shells.len());
        if number == shells.len() {
            shells.push(vec![]);
        }
        shells[number].push(t);
    }
    shells
}

/// Negative for a hollow.
fn volume_of(surface: &Surface, triangles: impl IntoIterator<Item = usize>) -> f64 {
    let mut origin = None;
    let mut volume = 0.0;
    for t in triangles {
        let own = corners(surface, t);
        let origin = *origin.get_or_insert(own[0]);
        let [a, b, c] = own.map(|p| minus(p, origin));
        volume += dot(a, cross(b, c)) / 6.0;
    }
    volume
}

/// The solid angles under which the point sees the triangles add up to a full turn. It must lie on none of them.
fn is_around(surface: &Surface, triangles: &[usize], point: Vec3) -> bool {
    let half: f64 = triangles
        .iter()
        .map(|t| {
            let [a, b, c] = corners(surface, *t).map(|p| minus(p, point));
            let [x, y, z] = [a, b, c].map(length);
            dot(a, cross(b, c)).atan2(x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y)
        })
        .sum();
    half > std::f64::consts::PI
}

/// The largest first.
pub fn bodies_of(surface: &Surface) -> Vec<Body> {
    let shells = shells_of(surface).into_iter().map(|triangles| {
        let volume = volume_of(surface, triangles.iter().copied());
        (triangles, volume)
    });
    let (mut outer, others): (Vec<_>, Vec<_>) = shells.partition(|(_, volume)| *volume > 0.0);
    outer.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut hollows = vec![vec![]; outer.len()];
    for (hollow, volume) in others.into_iter().filter(|(_, volume)| *volume < 0.0) {
        let inside = corners(surface, hollow[0])[0];
        // The smallest around it: a body can lie in the hollow of another one.
        let around = outer
            .iter()
            .rposition(|(shell, own)| *own > -volume && is_around(surface, shell, inside));
        if let Some(around) = around {
            hollows[around].push(hollow);
        }
    }
    let bodies = outer.into_iter().zip(hollows).map(|((shell, volume), hollows)| {
        if hollows.is_empty() {
            return Body {
                shells: vec![shell],
                volume,
            };
        }
        let mut shells = vec![shell];
        shells.extend(hollows);
        let volume = volume_of(surface, shells.iter().flatten().copied());
        Body { shells, volume }
    });
    bodies.collect()
}

/// Leaves out points without a triangle.
pub fn compact(points: &[Vec3], triangles: &[[usize; 3]]) -> Surface {
    let mut numbers = vec![u32::MAX; points.len()];
    let mut used = vec![];
    let mut number = |p: usize| {
        if numbers[p] == u32::MAX {
            numbers[p] = used.len() as u32;
            used.push(points[p]);
        }
        numbers[p]
    };
    let triangles = triangles.iter().map(|t| t.map(&mut number)).collect();
    Surface {
        points: used,
        triangles,
    }
}

/// For each triangle also the mesh it comes from and its number there.
struct Traced {
    surface: Surface,
    from: Vec<u32>,
    numbers: Vec<u32>,
}

fn traced(solid: &Manifold) -> Traced {
    let mesh = solid.to_meshgl64();
    // Points where two meshes meet are there twice.
    let mut joined: Vec<usize> = (0..mesh.num_vert()).collect();
    for (from, to) in mesh.merge_from_vert().iter().zip(mesh.merge_to_vert()) {
        joined[*from as usize] = to as usize;
    }
    let mut from = vec![0; mesh.num_tri()];
    let starts = mesh.run_index();
    for (run, id) in mesh.run_original_id().iter().enumerate() {
        from[starts[run] as usize / 3..starts[run + 1] as usize / 3].fill(*id);
    }
    let (points, corners) = (mesh.vert_properties(), mesh.tri_verts());
    let triangles: Vec<_> = corners
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|p| joined[p as usize]))
        .collect();
    Traced {
        surface: compact(points.as_chunks::<3>().0, &triangles),
        from,
        numbers: mesh.face_id().into_iter().map(|n| n as u32).collect(),
    }
}

fn solid_of(surface: &Surface, id: u32, triangles: &[usize]) -> Result<Manifold, CsgError> {
    let corners: Vec<u64> = triangles
        .iter()
        .flat_map(|t| surface.triangles[*t].map(u64::from))
        .collect();
    let numbers: Vec<u64> = triangles.iter().map(|t| *t as u64).collect();
    let runs = [0, corners.len() as u64];
    let options = MeshGL64Options::new()
        .runs(&runs, std::slice::from_ref(&id))
        .face_id(&numbers);
    Manifold::from_meshgl64(&MeshGL64::new_with_options(
        surface.points.as_flattened(),
        3,
        &corners,
        options,
    )?)
}

/// `result` may move by `deviation` to need fewer triangles, before the cut. Pockets are cut out of the part.
pub fn cut(result: &Surface, part: &Surface, deviation: f64, faces: &Faces, pockets: &[Pocket]) -> Result<Cut, String> {
    let unclear = |e| format!("the part has no clear inside and outside, so nothing can be cut with it ({e})");
    let id = reserve_ids(2);
    let corners_of: Vec<u64> = result.triangles.as_flattened().iter().map(|p| u64::from(*p)).collect();
    let whole = Manifold::from_mesh_f64(result.points.as_flattened(), 3, &corners_of).map_err(unclear)?;
    let uncut = traced(&whole.simplify(deviation)).surface;
    // Bodies of the part may touch or overlap; the computation takes them as one.
    let inside = bodies_of(part);
    let sides = if inside.len() > 1 {
        let each = inside.iter().map(|b| solid_of(part, id + 1, &b.shells.concat()));
        Manifold::batch_union(&each.collect::<Result<Vec<_>, _>>().map_err(unclear)?)
    } else {
        solid_of(part, id + 1, &(0..part.triangles.len()).collect::<Vec<_>>()).map_err(unclear)?
    };
    let limits = if pockets.is_empty() {
        sides
    } else {
        sides.difference(&Manifold::batch_union(
            &pockets.iter().map(pocket_in).collect::<Vec<_>>(),
        ))
    };
    let all: Vec<usize> = (0..uncut.triangles.len()).collect();
    let within = solid_of(&uncut, id, &all).map_err(unclear)?.intersection(&limits);
    within.status().map_err(unclear)?;
    let Traced { surface, from, numbers } = traced(&within);
    let bodies = bodies_of(&surface);
    if bodies.is_empty() {
        return Err("nothing of the result is dense enough yet: let it compute longer".into());
    }

    // Taken before the cut, as the computation joins cells across gaps too narrow for them.
    let around = bodies_of(&uncut);
    let mut around_triangle = vec![None; uncut.triangles.len()];
    for (number, body) in around.iter().enumerate() {
        for t in body.shells.iter().flatten() {
            around_triangle[*t] = Some(number);
        }
    }
    let mut groups: Vec<(Option<usize>, Vec<&Body>)> = vec![];
    for body in &bodies {
        let outer = &body.shells[0];
        let group = match outer.iter().find(|t| from[**t] == id) {
            Some(free) => around_triangle[numbers[*free] as usize],
            None => {
                let corner = corners(&surface, outer[0])[0];
                around.iter().rposition(|b| is_around(&uncut, &b.shells[0], corner))
            }
        };
        match groups.iter_mut().find(|(own, _)| *own == group) {
            Some((_, own)) => own.push(body),
            None => groups.push((group, vec![body])),
        }
    }
    let touches = |some: &[&Body], faces: &HashSet<u32>| {
        let mut own = some.iter().flat_map(|b| b.shells.iter().flatten());
        own.any(|t| from[*t] == id + 1 && faces.contains(&numbers[*t]))
    };
    let Faces { held, loaded, moved } = faces;
    let carries: Vec<&Body> = groups
        .into_iter()
        .map(|(_, group)| group)
        .filter(|group| {
            touches(group, held)
                && (loaded.is_empty() || touches(group, loaded))
                && (moved.is_empty() || moved.iter().any(|faces| touches(group, faces)))
        })
        .flatten()
        .collect();
    let complete = !carries.is_empty() && moved.iter().all(|faces| touches(&carries, faces));
    let kept = if complete {
        carries.into_iter().cloned().collect()
    } else {
        bodies
    };
    Ok(Cut {
        surface,
        kept,
        joined: complete || held.is_empty(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Boxes between two corners as one surface without shared points; one with its corners the other way around is a hollow.
    fn boxes(all: &[[Vec3; 2]]) -> Surface {
        let sides = [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ];
        let corner = |[min, max]: [Vec3; 2], c: usize| [0, 1, 2].map(|d| if c >> d & 1 == 0 { min[d] } else { max[d] });
        let triangles = (0..all.len() as u32).flat_map(|b| {
            let all = sides.iter().flat_map(|[a, b, c, d]| [[*a, *b, *c], [*a, *c, *d]]);
            all.map(move |t| t.map(|p| 8 * b + p))
        });
        Surface {
            points: all.iter().flat_map(|one| (0..8).map(|c| corner(*one, c))).collect(),
            triangles: triangles.collect(),
        }
    }

    const PART: [Vec3; 2] = [[0.0; 3], [40.0, 20.0, 20.0]];

    /// Held at x = 0 and loaded at the other end
    fn ends() -> Faces {
        Faces {
            held: HashSet::from([0, 1]),
            loaded: HashSet::from([2, 3]),
            moved: vec![],
        }
    }

    fn close(found: f64, exact: f64) {
        assert!((found / exact - 1.0).abs() < 1e-9, "{found}, not {exact}");
    }

    #[test]
    fn what_joins_the_loads_with_the_supports_is_kept_up_to_the_sides_of_the_part() {
        let bar = [[-1.0, 2.0, -1.0], [41.0, 8.0, 21.0]];
        let hollow = [[25.0, 6.0, 15.0], [15.0, 4.0, 5.0]];
        let loose = [[10.0, 12.0, 5.0], [20.0, 18.0, 15.0]];
        let found = cut(&boxes(&[loose, hollow, bar]), &boxes(&[PART]), 0.0, &ends(), &[]).unwrap();
        assert!(found.joined);
        assert_eq!(found.kept.len(), 1);
        assert_eq!(found.kept[0].shells.len(), 2);
        close(found.kept[0].volume, 40.0 * 6.0 * 20.0 - 10.0 * 2.0 * 10.0);
        // Without a support nothing is loose.
        let all = cut(
            &boxes(&[loose, hollow, bar]),
            &boxes(&[PART]),
            0.0,
            &Faces::default(),
            &[],
        )
        .unwrap();
        assert!(all.joined);
        assert_eq!(all.kept.len(), 2);
    }

    #[test]
    fn pieces_do_not_join_and_an_output_has_to_be_reached() {
        let pieces = boxes(&[
            [[-1.0; 3], [10.0, 21.0, 21.0]],
            [[30.0, -1.0, -1.0], [41.0, 21.0, 21.0]],
        ]);
        let found = |faces: &Faces| {
            let found = cut(&pieces, &boxes(&[PART]), 0.0, faces, &[]).unwrap();
            (found.joined, found.kept.len())
        };
        assert_eq!(found(&ends()), (false, 2));
        let left = HashSet::from([0, 1]);
        let near = Faces {
            loaded: left.clone(),
            moved: vec![left],
            ..ends()
        };
        assert_eq!(found(&near), (true, 1));
        let far = Faces {
            moved: vec![HashSet::from([2, 3])],
            ..near
        };
        assert_eq!(found(&far), (false, 2));
    }

    #[test]
    fn bodies_of_a_part_that_overlap_count_as_one() {
        let part = boxes(&[[[0.0; 3], [24.0, 20.0, 20.0]], [[16.0, 0.0, 0.0], [40.0, 20.0, 20.0]]]);
        let faces = Faces {
            loaded: HashSet::from([14, 15]),
            ..ends()
        };
        let found = cut(&boxes(&[[[-1.0; 3], [41.0, 21.0, 21.0]]]), &part, 0.0, &faces, &[]).unwrap();
        assert!(found.joined);
        close(found.kept.iter().map(|b| b.volume).sum(), 16_000.0);
    }

    #[test]
    fn a_pocket_is_cut_out_and_an_open_part_is_refused() {
        let whole = boxes(&[[[-1.0; 3], [41.0, 21.0, 21.0]]]);
        let pocket = Pocket {
            from: [20.0, 10.0, 12.0],
            to: [20.0, 10.0, 20.0],
            radius: 5.0,
        };
        let found = cut(&whole, &boxes(&[PART]), 0.0, &ends(), &[pocket]).unwrap();
        close(found.kept[0].volume, 16_000.0 - 25.0 * std::f64::consts::PI * 8.0);
        let mut open = boxes(&[PART]);
        open.triangles.pop();
        assert!(
            cut(&whole, &open, 0.0, &ends(), &[])
                .err()
                .unwrap()
                .contains("no clear inside")
        );
    }
}
