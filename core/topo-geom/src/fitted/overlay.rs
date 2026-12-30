//! Any closed part: cubes inside, and around them a layer of cells drawn onto the surface wherever the cubes make
//! stairs. Holes get two rows.

use super::ledges::{Ledge, ledges};
use super::mirror::{self, Plane};
use super::shapes::{Cylinder, Shapes, across};
use super::skin::{Question, Skin};
use super::smooth::{side_middle, side_normal, smooth};
use super::voxels::Voxels;
use super::{Cells, Sides, corners, count, normalized, tidy};
use crate::angle::{angle_of, cos, sin};
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use crate::{Faces, Surface};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI};
use topo_core::job::{Context, JobError};

/// How deep the two rows around a hole reach into the cubes, in cells: the layer is drawn out from there.
const ROWS: f64 = 0.6;

const XYZ: [Vec3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// `narrow` are the faces that the mesh leaves out. With `rows` walls get straight rows over their whole height, also those
/// with a slight draft or a ledge. Holes get two around them, unless the mesh has to be `close` to the part. With `mirrored`
/// the cubes end at the mirror planes of the part, and the mesh falls onto itself; a part without one is refused, or with
/// `close` gets a mesh in one piece. `known` are planes normal to x, y and z that count as mirror planes in any case.
#[allow(clippy::too_many_arguments)]
pub fn mesh(
    surface: &Surface,
    faces: &Faces,
    shapes: &Shapes,
    narrow: &[bool],
    rows: bool,
    close: bool,
    mirrored: bool,
    known: [Option<f64>; 3],
    size: f64,
    cx: &Context<'_>,
) -> Result<(Cells, Sides), JobError> {
    let no = |why: String| JobError::BadInput(format!("no mesh along the surface of this part: {why}"));
    let axes = along(frame(surface, shapes, size, cx)?, known);
    let turn = |p: Vec3| axes.map(|a| dot(a, p));
    let surface = &Surface {
        points: surface.points.iter().map(|p| turn(*p)).collect(),
        triangles: surface.triangles.clone(),
    };
    let mut mirrors = if mirrored {
        mirror::planes(surface, XYZ, cx)?
    } else {
        [None; 3]
    };
    for (d, at) in known.into_iter().enumerate() {
        if let (true, Some(at)) = (mirrored, at)
            && let Some(own) = axes.iter().position(|a| a[d].abs() > 0.5)
        {
            mirrors[own] = Some(Plane {
                normal: XYZ[own],
                at: at * axes[own][d],
            });
        }
    }
    if mirrored && !close && mirrors.iter().all(Option::is_none) {
        return Err(no("it has no mirror plane".into()));
    }
    let mut shapes = shapes.clone();
    shapes.planes.iter_mut().for_each(|p| p.normal = turn(p.normal));
    for c in &mut shapes.cylinders {
        (c.axis, c.center) = (turn(c.axis), turn(c.center));
    }
    let ledges = if rows {
        ledges(surface, faces, &shapes.widths, size)
    } else {
        vec![]
    };
    let mut narrow = narrow.to_vec();
    ledges.iter().for_each(|l| narrow[l.face as usize] = false);
    let voxels = Voxels::new(
        surface,
        faces,
        &narrow,
        &shapes,
        rows.then_some(&ledges),
        mirrors.map(|m| Some(m?.at)),
        size,
        cx,
    );
    cx.check_cancelled()?;
    let mut voxels = voxels.map_err(no)?;
    let holes: Vec<_> = shapes
        .cylinders
        .iter()
        .filter(|_| !close)
        .filter_map(|c| hole(surface, faces, c))
        .collect();
    voxels.widen(&holes, ROWS * size, size);
    let mut made = voxels.cells();
    drop(voxels);
    let skin = Skin::new(surface, faces, &narrow, size, cx)?;

    let (outer, owner) = outer_sides(&made.cells);
    let mut sides = Sides {
        faces: name(&made.points, &outer, &skin, &ledges, size, cx)?,
        corners: outer,
    };
    let mut along = vec![false; faces.areas.len()];
    for p in &shapes.planes {
        along[p.face as usize] = p.normal.iter().any(|x| x.abs() > 1.0 - 1e-6);
    }
    let on = layered(&made.points, &sides, &owner, &skin, &along, size, cx);
    cx.check_cancelled()?;
    extrude(&mut made, &mut sides, |face| on[face as usize], [0.6 * size, 0.0], None);
    for ledge in &ledges {
        for rows_left in (1..=count(ledge.width, size)).rev() {
            let wall = Some((ledge, &skin, rows_left));
            extrude(&mut made, &mut sides, |face| face == ledge.outer, [0.0; 2], wall);
        }
    }
    let mut round: BTreeSet<u32> = holes.iter().map(|(c, _)| c.face).collect();
    floors(&mut made.points, &sides, &mut round, 0.3 * size);
    extrude(
        &mut made,
        &mut sides,
        |face| round.contains(&face),
        [0.3 * size, 0.3 * size],
        None,
    );
    // Half of the mesh is enough up to here, and rounding cannot make the halves differ.
    for mirror in &mut mirrors {
        *mirror = mirror.filter(|plane| mirror::halve(&mut made, &mut sides, plane, size));
    }
    smooth(
        &mut made,
        &sides,
        &skin,
        mirrors.map(|m| Some(m?.at)),
        close.then_some(surface),
        size,
        cx,
    )?;
    for plane in mirrors.iter().flatten() {
        let image = mirror::unfold(&mut made, plane).ok_or_else(|| no("its halves would overlap".into()))?;
        mirror::unfold_sides(&mut sides, &image, plane, (surface, faces, &narrow), cx)?;
    }
    for p in &mut made.points {
        *p = (0..3).fold([0.0; 3], |sum, d| add(sum, scale(axes[d], p[d])));
    }
    Ok((made, sides))
}

/// Directions of the cubes: the one of the largest flat or round face, and across it the one that most of the surface
/// follows.
fn frame(surface: &Surface, shapes: &Shapes, size: f64, cx: &Context<'_>) -> Result<[Vec3; 3], JobError> {
    let planes = shapes.planes.iter().map(|p| (p.area, p.normal));
    let cylinders = shapes.cylinders.iter().map(|c| (c.area, c.axis));
    let largest = planes
        .chain(cylinders)
        .reduce(|a, b| if b.0 > a.0 * (1.0 + 1e-6) { b } else { a });
    let Some((_, first)) = largest else {
        return Ok(XYZ);
    };
    let first = tidy(first);
    let start = across(first);
    let other = cross(first, start);
    // Walls along the first direction: which way they face, up to quarters of a turn
    let mut ways: Vec<(f64, f64)> = vec![];
    for t in 0..surface.triangles.len() as u32 {
        let [a, b, c] = corners(surface, t);
        let doubled = cross(sub(b, a), sub(c, a));
        let area = length(doubled);
        if area > 0.0 && dot(doubled, first).abs() < 1e-3 * area {
            let angle = angle_of(dot(doubled, start), dot(doubled, other));
            ways.push(((angle + PI) % FRAC_PI_2, area));
        }
    }
    ways.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let whole: f64 = ways.iter().map(|w| w.1).sum();
    const CLOSE: f64 = 2e-3;
    let once: Vec<_> = ways.to_vec();
    ways.extend(once.iter().filter(|w| w.0 < CLOSE).map(|w| (w.0 + FRAC_PI_2, w.1)));
    let (mut best, mut end, mut sum) = ((0.0, 0.0), 0, 0.0);
    for i in 0..once.len() {
        while end < ways.len() && ways[end].0 <= ways[i].0 + CLOSE {
            sum += ways[end].1;
            end += 1;
        }
        if sum > best.0 * (1.0 + 1e-6) {
            let mean = ways[i..end].iter().fold(0.0, |s, w| s + w.0 * w.1) / sum;
            best = (sum, mean);
        }
        sum -= ways[i].1;
    }
    let second = if best.0 > 0.2 * whole {
        add(scale(start, cos(best.1)), scale(other, sin(best.1)))
    } else if mirror::planes(surface, [start, other, first], cx)?[..2]
        .iter()
        .any(Option::is_some)
    {
        // A round part that is mirrored along x, y or z, or in between
        start
    } else {
        // A round part: along the line between the two holes farthest from each other
        let centers = shapes
            .cylinders
            .iter()
            .filter(|c| dot(c.axis, first).abs() > 1.0 - 1e-6);
        let centers: Vec<Vec3> = centers
            .map(|c| sub(c.center, scale(first, dot(c.center, first))))
            .collect();
        let pairs = centers.iter().flat_map(|a| centers.iter().map(move |b| sub(*b, *a)));
        let far = pairs.fold([0.0; 3], |m, d| if length(d) > length(m) + 1e-3 { d } else { m });
        if length(far) > size { far } else { start }
    };
    let second = tidy(normalized(sub(second, scale(first, dot(second, first)))));
    Ok([second, cross(first, second), first])
}

/// The same directions with those of the `known` planes among them. Free surfaces turn a frame by a trace, and what is
/// left of a face could turn it by any angle.
fn along(frame: [Vec3; 3], known: [Option<f64>; 3]) -> [Vec3; 3] {
    const NEARLY: f64 = 0.99;
    let mut axes = frame;
    for d in (0..3).filter(|d| known[*d].is_some()) {
        let Some(own) = (0..3).find(|i| axes[*i][d].abs() > NEARLY) else {
            return XYZ;
        };
        let way = axes[own][d].signum();
        axes[own] = scale(XYZ[d], way);
        let [next, last] = [(own + 1) % 3, (own + 2) % 3];
        let across = sub(axes[next], scale(axes[own], dot(axes[next], axes[own])));
        axes[next] = tidy(normalized(across));
        axes[last] = cross(axes[own], axes[next]);
    }
    axes
}

/// The cylinder with its ends along the axis, if it is a hole all around and not an outside or a rounded edge.
fn hole<'a>(surface: &Surface, faces: &Faces, c: &'a Cylinder) -> Option<(&'a Cylinder, [f64; 2])> {
    const ALL_AROUND: f64 = 0.7;
    let mut ends = [f64::INFINITY, f64::NEG_INFINITY];
    let mut inwards = 0.0;
    for t in (0..surface.triangles.len() as u32).filter(|t| faces.of_triangle[*t as usize] == c.face) {
        let at = corners(surface, t);
        for p in at {
            let along = dot(p, c.axis);
            ends = [ends[0].min(along), ends[1].max(along)];
        }
        inwards += dot(cross(sub(at[1], at[0]), sub(at[2], at[0])), sub(c.center, at[0]));
    }
    let whole = 2.0 * PI * c.radius * (ends[1] - ends[0]);
    (inwards > 0.0 && c.area > ALL_AROUND * whole).then_some((c, ends))
}

/// The sides that only one cell has, seen from outside counterclockwise, and that cell.
fn outer_sides(cells: &[[u32; 8]]) -> (Vec<[u32; 4]>, Vec<u32>) {
    const SIDES: [[usize; 4]; 6] = [
        [0, 4, 7, 3],
        [1, 2, 6, 5],
        [0, 1, 5, 4],
        [3, 7, 6, 2],
        [0, 3, 2, 1],
        [4, 5, 6, 7],
    ];
    let side = |n: u32| SIDES[n as usize % 6].map(|i| cells[n as usize / 6][i]);
    let mut all: Vec<([u32; 4], u32)> = (0..6 * cells.len() as u32)
        .map(|n| (super::sorted(side(n)), n))
        .collect();
    all.sort_unstable();
    let mut outer: Vec<u32> = all
        .chunk_by(|a, b| a.0 == b.0)
        .filter(|s| s.len() == 1)
        .map(|s| s[0].1)
        .collect();
    outer.sort_unstable();
    (
        outer.iter().map(|n| side(*n)).collect(),
        outer.iter().map(|n| n / 6).collect(),
    )
}

struct Edge {
    /// In the direction of the first side
    ends: [u32; 2],
    sides: [u32; 2],
}

/// Between two sides each: a closed surface that does not touch itself.
fn edges(sides: &[[u32; 4]]) -> Vec<Edge> {
    let mut all: Vec<([u32; 2], u32)> = vec![];
    for (s, side) in sides.iter().enumerate() {
        for i in 0..4 {
            let (a, b) = (side[i], side[(i + 1) % 4]);
            all.push(([a.min(b), a.max(b)], (4 * s + i) as u32));
        }
    }
    all.sort_unstable();
    all.as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let (s, i) = (pair[0].1 / 4, pair[0].1 as usize % 4);
            let side = sides[s as usize];
            Edge {
                ends: [side[i], side[(i + 1) % 4]],
                sides: [s, pair[1].1 / 4],
            }
        })
        .collect()
}

/// The face of the part for each side: close and facing the same way; where it is a draw, neighbors agree.
fn name(
    points: &[Vec3],
    sides: &[[u32; 4]],
    skin: &Skin<'_>,
    ledges: &[Ledge],
    size: f64,
    cx: &Context<'_>,
) -> Result<Vec<u32>, JobError> {
    const FACING: f64 = 0.8;
    const NEIGHBOR: f64 = 0.25;
    let mut questions = vec![];
    let mut first = vec![];
    for side in sides {
        let (place, normal) = (side_middle(points, side), side_normal(points, side));
        first.push(questions.len());
        let ask = |face| Question { place, face, normal };
        questions.extend(skin.near(place, 2.5 * size).map(ask));
        if questions.len() == first[first.len() - 1] {
            questions.extend(skin.near(place, f64::INFINITY).map(ask));
        }
    }
    first.push(questions.len());
    cx.check_cancelled()?;
    let costs: Vec<f64> = skin
        .ask(&questions, cx)
        .iter()
        .zip(&questions)
        .map(|(a, q)| {
            let mut off = a.off / size;
            for l in ledges {
                // Each wall stays on its side of the ledge between them, and the row to the outer one is still missing.
                let beyond = (q.place[2] - l.at) * l.way > 0.0;
                if q.face == l.outer && !beyond && q.normal[2].abs() < 0.5 {
                    off = (off - l.width / size).max(0.0);
                } else if q.face == l.face || q.face == if beyond { l.outer } else { l.inner } {
                    off += 3.0;
                }
            }
            off + FACING * (1.0 - dot(a.normal, q.normal))
        })
        .collect();
    let mut neighbors = vec![vec![]; sides.len()];
    for Edge { sides: [a, b], .. } in edges(sides) {
        neighbors[a as usize].push(b);
        neighbors[b as usize].push(a);
    }
    let mut names = vec![u32::MAX; sides.len()];
    // The first turn asks no neighbors.
    for turn in 0..20 {
        let mut same = true;
        for s in 0..sides.len() {
            let cost = |i: usize| {
                let agree = neighbors[s].iter().filter(|n| names[**n as usize] == questions[i].face);
                costs[i] - if turn > 0 { NEIGHBOR * agree.count() as f64 } else { 0.0 }
            };
            let best = (first[s]..first[s + 1]).min_by(|a, b| cost(*a).total_cmp(&cost(*b)));
            let Some(best) = best else {
                return Err(JobError::BadInput(
                    "no mesh along the surface of this part: all its faces are narrower than a cell".into(),
                ));
            };
            same &= names[s] == questions[best].face;
            names[s] = questions[best].face;
        }
        if same {
            break;
        }
    }
    Ok(names)
}

/// Faces that get a layer: those where a cube has two sides on them, never one `along` the cubes, and what they run into
/// without an outer edge.
fn layered(
    points: &[Vec3],
    sides: &Sides,
    owner: &[u32],
    skin: &Skin<'_>,
    along: &[bool],
    size: f64,
    cx: &Context<'_>,
) -> Vec<bool> {
    /// Cosine of the angle up to which two faces run into each other smoothly
    const SMOOTH: f64 = 0.766;
    /// Share of the edge between two faces that has to be so.
    const MUCH: f64 = 0.3;
    let mut on = vec![false; along.len()];
    let mut pairs: Vec<(u32, u32)> = owner.iter().copied().zip(sides.faces.iter().copied()).collect();
    pairs.sort_unstable();
    // On a face along the cubes two such sides are only a name gone wrong at its rim.
    for pair in pairs.windows(2).filter(|p| p[0] == p[1] && !along[p[0].1 as usize]) {
        on[pair[0].1 as usize] = true;
    }
    let between: Vec<Edge> = edges(&sides.corners)
        .into_iter()
        .filter(|e| sides.faces[e.sides[0] as usize] != sides.faces[e.sides[1] as usize])
        .collect();
    let questions: Vec<Question> = between
        .iter()
        .flat_map(|e| {
            let [a, b] = e.ends.map(|p| points[p as usize]);
            e.sides.map(|s| Question {
                place: scale(add(a, b), 0.5),
                face: sides.faces[s as usize],
                normal: [0.0; 3],
            })
        })
        .collect();
    let answers = skin.ask(&questions, cx);
    let mut met: BTreeMap<[u32; 2], (usize, usize)> = BTreeMap::new();
    for (edge, true_faces) in between.iter().zip(answers.chunks(2)) {
        let [a, b] = edge.sides.map(|s| sides.corners[s as usize]);
        let bend = dot(
            sub(side_middle(points, &b), side_middle(points, &a)),
            side_normal(points, &a),
        );
        let runs_on = bend > 1e-9 * size || dot(true_faces[0].normal, true_faces[1].normal) > SMOOTH;
        let mut pair = edge.sides.map(|s| sides.faces[s as usize]);
        pair.sort_unstable();
        let (all, so) = met.entry(pair).or_default();
        *all += 1;
        *so += usize::from(runs_on);
    }
    loop {
        let before = on.clone();
        for ([a, b], (all, so)) in &met {
            if *so as f64 > MUCH * *all as f64 && (on[*a as usize] || on[*b as usize]) {
                (on[*a as usize], on[*b as usize]) = (true, true);
            }
        }
        if on == before {
            return on;
        }
    }
}

/// Adds the faces that the `round` ones run into at an inner edge, like the floor of a blind hole. Rows on the wall alone
/// would only lie on the floor there, with a gap in between. The cubes were not taken out below these faces, so their sides
/// go down by `deep` to make room.
fn floors(points: &mut [Vec3], sides: &Sides, round: &mut BTreeSet<u32>, deep: f64) {
    let walls = round.clone();
    let mut met: BTreeMap<[u32; 2], [usize; 2]> = BTreeMap::new();
    for Edge { sides: [s, t], .. } in edges(&sides.corners) {
        let [a, b] = [s, t].map(|s| sides.faces[s as usize]);
        if a != b {
            let [this, other] = [s, t].map(|s| sides.corners[s as usize]);
            let bend = dot(
                sub(side_middle(points, &other), side_middle(points, &this)),
                side_normal(points, &this),
            );
            met.entry([a.min(b), a.max(b)]).or_default()[usize::from(bend > 0.0)] += 1;
        }
    }
    loop {
        let before = round.len();
        for ([a, b], [outer, inner]) in &met {
            if inner > outer && (round.contains(a) || round.contains(b)) {
                round.extend([a, b]);
            }
        }
        if round.len() == before {
            break;
        }
    }
    let mut below = BTreeMap::new();
    for (side, face) in sides.corners.iter().zip(&sides.faces) {
        if round.contains(face) && !walls.contains(face) {
            let normal = side_normal(points, side);
            below.extend(side.map(|p| (p, sub(points[p as usize], scale(normal, deep)))));
        }
    }
    for (p, place) in below {
        points[p as usize] = place;
    }
}

/// Puts a layer of cells on the sides whose faces are `on`: their points move inwards by the first of `shift`, the new
/// ones lie outwards by the second.
///
/// At a ledge the new points lie towards its outer wall instead, with room for that many rows, and the new sides beside
/// its inner wall lie on it.
fn extrude(
    made: &mut Cells,
    sides: &mut Sides,
    on: impl Fn(u32) -> bool,
    shift: [f64; 2],
    ledge: Option<(&Ledge, &Skin<'_>, usize)>,
) {
    let covered: Vec<bool> = sides.faces.iter().map(|f| on(*f)).collect();
    let mut normals = vec![[0.0; 3]; made.points.len()];
    for (side, _) in sides.corners.iter().zip(&covered).filter(|(_, on)| **on) {
        let normal = side_normal(&made.points, side);
        side.iter()
            .for_each(|p| normals[*p as usize] = add(normals[*p as usize], normal));
    }
    let mut above = vec![u32::MAX; made.points.len()];
    for p in sides
        .corners
        .iter()
        .zip(&covered)
        .filter(|(_, on)| **on)
        .flat_map(|(s, _)| *s)
    {
        let p = p as usize;
        if above[p] == u32::MAX {
            above[p] = made.points.len() as u32;
            let (at, sum) = (made.points[p], normals[p]);
            let normal = scale(sum, 1.0 / length(sum).max(1e-30));
            made.points.push(match ledge {
                Some((ledge, skin, rows)) => {
                    let wall = skin.answer(Question {
                        place: at,
                        face: ledge.outer,
                        normal,
                    });
                    add(at, scale(sub(wall.place, at), 1.0 / rows as f64))
                }
                None => add(at, scale(normal, shift[1])),
            });
            made.points[p] = sub(at, scale(normal, shift[0]));
        }
    }
    let between = edges(&sides.corners);
    for (side, _) in sides.corners.iter_mut().zip(&covered).filter(|(_, on)| **on) {
        let [a, b, c, d] = *side;
        let top = side.map(|p| above[p as usize]);
        made.cells.push([a, b, c, d, top[0], top[1], top[2], top[3]]);
        *side = top;
    }
    for Edge {
        ends: [a, b],
        sides: [s, t],
    } in between
    {
        let (a, b, beside) = match (covered[s as usize], covered[t as usize]) {
            (true, false) => (a, b, t),
            (false, true) => (b, a, s),
            _ => continue,
        };
        sides.corners.push([a, b, above[b as usize], above[a as usize]]);
        let beside = sides.faces[beside as usize];
        let on_ledge = ledge.filter(|(l, ..)| l.inner == beside);
        sides.faces.push(on_ledge.map_or(beside, |(l, ..)| l.face));
    }
}
