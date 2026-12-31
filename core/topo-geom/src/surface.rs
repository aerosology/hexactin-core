//! What the edges of a surface tell: whether it is closed, which way its triangles face, and where its faces end.

use crate::angle::sin;
use crate::memory::{CHUNK, Table, number_of, numbered, push, room_for};
use crate::scan::bad;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::weld::join;
use crate::{Faces, Report, Surface, Unit};
use topo_core::job::{Context, JobError, try_vec};

/// Triangles lower than this share of the part's size have no reliable normal: rounding of the points turns it.
const SLIVER: f64 = 1e-5;
/// The same for an STL far from the origin, as a share of the distance: its numbers have 24 bits.
const SLIVER_FAR: f64 = 1e-6;
/// Two normals count as closer than an angle only below this share of it. So an edge of exactly 45° separates at 45°
/// all along, whatever the rounding.
const BELOW: f64 = 0.999;

const NONE: u32 = u32::MAX;

struct Link {
    triangles: [u32; 2],
    /// The distance between the tips of the two unit normals, squared: 4 sin²(angle / 2).
    bend: f32,
}

/// All that grouping into faces needs, whatever the angle.
#[derive(Default)]
pub struct Links {
    links: Vec<Link>,
    /// Of each link, apart from it: grouping hardly needs them.
    points: Vec<[u32; 2]>,
    /// Edges with one triangle or more than two.
    rims: Vec<[u32; 2]>,
    areas: Vec<f64>,
}

/// Turns the triangles where that is unambiguous, and reports on the rest. `sides` is given for the outer surface of a
/// mesh: its triangles face the right way, and both halves of a quadrilateral have the same side.
pub fn examine(
    surface: &mut Surface,
    dropped: usize,
    sides: Option<&[u32]>,
    cx: &Context<'_>,
) -> Result<(Report, Links), JobError> {
    let count = surface.triangles.len();
    if count > NONE as usize / 3 {
        return bad("the surface has too many triangles");
    }
    let (min, max) = bounds(&surface.points);
    let extent = sub(max, min);
    if length(extent) < 1e-60 {
        return bad("the part has no size");
    }

    cx.check_cancelled()?;
    let half = sides_by_edge(&surface.triangles)?;
    cx.check_cancelled()?;

    let mut links: Vec<Link> = room_for(3 * count / 2)?;
    let mut link_points: Vec<[u32; 2]> = room_for(3 * count / 2)?;
    let mut twisted = Vec::new();
    let (mut open_edges, mut crowded_edges) = (Vec::new(), Vec::new());
    let mut rims = Vec::new();
    let mut at_rim = try_vec(false, count)?;
    let mut body = numbered(count)?;
    for edge in half.chunk_by(|a, b| a.0 == b.0) {
        let points = [(edge[0].0 >> 32) as u32, edge[0].0 as u32];
        for (_, h) in &edge[1..] {
            join(&mut body, edge[0].1 / 3, h / 3);
        }
        if let [(_, g), (_, h)] = edge {
            let forward = |h: u32| surface.triangles[h as usize / 3][h as usize % 3] == points[0];
            if links.len().is_multiple_of(CHUNK) {
                cx.check_cancelled()?;
            }
            push(&mut twisted, forward(*g) == forward(*h))?;
            link_points.push(points);
            links.push(Link {
                triangles: [g / 3, h / 3],
                bend: 0.0,
            });
            continue;
        }
        let list = if edge.len() == 1 {
            &mut open_edges
        } else {
            &mut crowded_edges
        };
        push(list, points)?;
        push(&mut rims, points)?;
        edge.iter().for_each(|(_, h)| at_rim[*h as usize / 3] = true);
    }
    drop(half);

    let mut turned = 0;
    let mut twisted_edges = Vec::new();
    if sides.is_none() {
        let turn = turns(surface, &links, &twisted, &at_rim, cx)?;
        for ((link, points), twisted) in links.iter().zip(&link_points).zip(&twisted) {
            let [a, b] = link.triangles.map(|t| turn[t as usize]);
            if *twisted == (a == b) {
                push(&mut twisted_edges, *points)?;
            }
        }
        for (corners, _) in surface.triangles.iter_mut().zip(&turn).filter(|(_, turn)| **turn) {
            corners.swap(1, 2);
            turned += 1;
        }
    }

    cx.check_cancelled()?;
    let areas = bends(surface, &mut links, &link_points, sides)?;
    let center = add(min, scale(extent, 0.5));
    let closed = rims.is_empty() && twisted_edges.is_empty();
    let report = Report {
        min,
        max,
        area: areas.iter().sum(),
        volume: closed.then(|| surface.triangles.iter().map(|t| wedge(surface, *t, center)).sum()),
        bodies: (0..count as u32).filter(|t| body[*t as usize] == *t).count(),
        unit: unit(extent),
        dropped,
        turned,
        open_edges,
        crowded_edges,
        twisted_edges,
    };
    Ok((
        report,
        Links {
            links,
            points: link_points,
            rims,
            areas,
        },
    ))
}

/// Every side of every triangle, three times the triangle plus the side, by the numbers of its two points. Sorted, so the
/// sides at the same edge are neighbors.
pub fn sides_by_edge(triangles: &[[u32; 3]]) -> Result<Vec<(u64, u32)>, JobError> {
    let mut sides: Vec<(u64, u32)> = room_for(3 * triangles.len())?;
    for (t, corners) in triangles.iter().enumerate() {
        for c in 0..3 {
            let (a, b) = (corners[c], corners[(c + 1) % 3]);
            sides.push((u64::from(a.min(b)) << 32 | u64::from(a.max(b)), (3 * t + c) as u32));
        }
    }
    sides.sort_unstable();
    Ok(sides)
}

/// A part of the usual size is between 1 mm and 1 m, which decides between the two units CAD programs write.
/// Centimeters and inches cannot be told from millimeters by the size.
fn unit(extent: Vec3) -> Unit {
    if extent.iter().all(|x| *x < 1.0) {
        Unit::Meter
    } else {
        Unit::Millimeter
    }
}

fn corners(surface: &Surface, triangle: [u32; 3]) -> [Vec3; 3] {
    triangle.map(|p| surface.points[p as usize])
}

/// The volume between a triangle and the point `from`, negative if the triangle faces it.
fn wedge(surface: &Surface, triangle: [u32; 3], from: Vec3) -> f64 {
    let [a, b, c] = corners(surface, triangle).map(|p| sub(p, from));
    dot(a, cross(b, c)) / 6.0
}

/// Area and volume; the volume means something only for a closed surface.
pub fn measure(surface: &Surface) -> (f64, f64) {
    let from = bounds(&surface.points).0;
    surface.triangles.iter().fold((0.0, 0.0), |(area, volume), t| {
        let [a, b, c] = corners(surface, *t);
        (
            area + length(cross(sub(b, a), sub(c, a))) / 2.0,
            volume + wedge(surface, *t, from),
        )
    })
}

struct Patch {
    triangles: usize,
    turned: usize,
    closed: bool,
    one_way: bool,
    volume: f64,
    min: Vec3,
    max: Vec3,
    /// The triangle whose corners come first, and whether it is turned: decides a tie.
    first: Option<([Vec3; 3], bool)>,
}

/// Which triangles have to be turned. Triangles connected by edges with two triangles form a patch.
///
/// - Inside a patch the minority is turned to fit the majority. A patch that cannot face one way (a Möbius strip) stays.
/// - A closed patch then faces outward. One that lies inside another is a hollow or a body of its own; the file decides
///   which by how it faces, so it is turned only together with the outermost patch around it.
fn turns(
    surface: &Surface,
    links: &[Link],
    twisted: &[bool],
    at_rim: &[bool],
    cx: &Context<'_>,
) -> Result<Vec<bool>, JobError> {
    let count = surface.triangles.len();
    let mut patch = numbered(count)?;
    // Whether a triangle faces the other way than the one it points to in `patch`.
    let mut turn = try_vec(false, count)?;
    let mut mixed = Vec::new();
    for (i, (link, twisted)) in links.iter().zip(twisted).enumerate() {
        if i % CHUNK == 0 {
            cx.check_cancelled()?;
        }
        let [a, b] = link.triangles.map(|t| settle(&mut patch, &mut turn, t));
        let differ = turn[link.triangles[0] as usize] ^ turn[link.triangles[1] as usize] ^ twisted;
        if a != b {
            // Both are roots, so `differ` is what separates them.
            patch[a.max(b) as usize] = a.min(b);
            turn[a.max(b) as usize] = differ;
        } else if differ {
            push(&mut mixed, a)?;
        }
    }
    for t in 0..count as u32 {
        settle(&mut patch, &mut turn, t);
    }

    let mut number = try_vec(NONE, count)?;
    let mut patches: Vec<Patch> = Vec::new();
    let origin = bounds(&surface.points).0;
    for t in 0..count {
        let r = patch[t] as usize;
        if number[r] == NONE {
            number[r] = patches.len() as u32;
            let new = Patch {
                triangles: 0,
                turned: 0,
                closed: true,
                one_way: true,
                volume: 0.0,
                min: [f64::INFINITY; 3],
                max: [f64::NEG_INFINITY; 3],
                first: None,
            };
            push(&mut patches, new)?;
        }
        let p = &mut patches[number[r] as usize];
        let volume = wedge(surface, surface.triangles[t], origin);
        p.triangles += 1;
        p.turned += usize::from(turn[t]);
        p.closed &= !at_rim[t];
        p.volume += if turn[t] { -volume } else { volume };
        let (min, max) = bounds(&corners(surface, surface.triangles[t]));
        for d in 0..3 {
            p.min[d] = p.min[d].min(min[d]);
            p.max[d] = p.max[d].max(max[d]);
        }
    }
    for r in mixed {
        patches[number[patch[r as usize] as usize] as usize].one_way = false;
    }

    let of = |t: usize| number[patch[t] as usize] as usize;
    if patches.iter().any(|p| 2 * p.turned == p.triangles) {
        for t in 0..count {
            let p = &mut patches[of(t)];
            if 2 * p.turned == p.triangles {
                let mut key = corners(surface, surface.triangles[t]);
                key.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                if p.first.as_ref().is_none_or(|(first, _)| key < *first) {
                    p.first = Some((key, turn[t]));
                }
            }
        }
    }
    // `flip`: the whole patch the other way than `turn` says.
    let mut flip: Vec<bool> = patches
        .iter()
        .map(|p| 2 * p.turned > p.triangles || p.first.as_ref().is_some_and(|(_, turned)| *turned))
        .collect();
    for (p, flip) in patches.iter_mut().zip(&flip) {
        if *flip {
            p.volume = -p.volume;
        }
    }

    let is_shell = |p: &Patch| p.closed && p.one_way;
    if patches.iter().any(|p| is_shell(p) && p.volume < 0.0) {
        let shells: Vec<u32> = (0..patches.len() as u32)
            .filter(|i| is_shell(&patches[*i as usize]))
            .collect();
        let around = outermost(surface, &patches, shells, &of, cx)?;
        for (i, p) in patches.iter().enumerate().filter(|(_, p)| is_shell(p)) {
            let decides = if around[i] == NONE {
                p
            } else {
                &patches[around[i] as usize]
            };
            flip[i] ^= decides.volume < 0.0;
        }
    }
    for (t, turn) in turn.iter_mut().enumerate() {
        let p = of(t);
        *turn = patches[p].one_way && (*turn ^ flip[p]);
    }
    Ok(turn)
}

struct Cells {
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Cells {
    /// `cell` gives the cell of an item, below `count`.
    fn new(items: &[u32], count: usize, cell: impl Fn(u32) -> usize) -> Result<Self, JobError> {
        let mut start = try_vec(0, count + 1)?;
        for i in items {
            start[cell(*i) + 1] += 1;
        }
        for c in 0..count {
            start[c + 1] += start[c];
        }
        let mut next = start.clone();
        let mut sorted = try_vec(0, items.len())?;
        for i in items {
            let at = &mut next[cell(*i)];
            sorted[*at as usize] = *i;
            *at += 1;
        }
        Ok(Self { start, items: sorted })
    }

    fn get(&self, cell: usize) -> &[u32] {
        &self.items[self.start[cell] as usize..self.start[cell + 1] as usize]
    }
}

/// The step from `min` to `max` in which `x` lies, of `n` steps. It never falls when x grows.
fn step(x: f64, min: f64, max: f64, n: usize) -> usize {
    if max > min {
        (((x - min) / (max - min) * n as f64) as usize).min(n - 1)
    } else {
        0
    }
}

/// For every patch the outermost shell around it, [`NONE`] if there is none.
///
/// A shell is looked up by its first point. Shells ask only for the points in their box, so thousands of pores take no
/// longer.
fn outermost(
    surface: &Surface,
    patches: &[Patch],
    mut shells: Vec<u32>,
    of: &dyn Fn(usize) -> usize,
    cx: &Context<'_>,
) -> Result<Vec<u32>, JobError> {
    let count = surface.triangles.len();
    let members = Cells::new(&numbered(count)?, patches.len(), |t| of(t as usize))?;
    let mut first = try_vec([f64::INFINITY; 3], patches.len())?;
    for (t, triangle) in surface.triangles.iter().enumerate() {
        let first = &mut first[of(t)];
        for p in corners(surface, *triangle) {
            if p < *first {
                *first = p;
            }
        }
    }
    // A shell inside another comes after it: its smallest point is never smaller, and its volume is. Neither depends on
    // the order of the triangles, also where shells of the same size cross each other.
    shells.sort_unstable_by(|a, b| {
        let [a, b] = [*a, *b].map(|i| i as usize);
        let by_volume = patches[b].volume.abs().total_cmp(&patches[a].volume.abs());
        first[a]
            .partial_cmp(&first[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(by_volume)
            .then(a.cmp(&b))
    });
    let mut rank = try_vec(0, patches.len())?;
    for (r, i) in shells.iter().enumerate() {
        rank[*i as usize] = r;
    }

    let (min, max) = bounds(&surface.points);
    let n = (1..).find(|n| n * n * n >= shells.len()).unwrap_or(1);
    let place = |p: Vec3| [0, 1, 2].map(|d| step(p[d], min[d], max[d], n));
    let space = Cells::new(&shells, n * n * n, |i| {
        let [x, y, z] = place(first[i as usize]);
        x + n * (y + n * z)
    })?;
    let mut around = try_vec(NONE, patches.len())?;
    let mut odd = try_vec(false, patches.len())?;
    let mut inside = Vec::new();
    for j in &shells {
        cx.check_cancelled()?;
        if around[*j as usize] != NONE {
            continue;
        }
        let q = &patches[*j as usize];
        inside.clear();
        let (low, high) = (place(q.min), place(q.max));
        for z in low[2]..=high[2] {
            for y in low[1]..=high[1] {
                for i in (low[0]..=high[0]).flat_map(|x| space.get(x + n * (y + n * z))) {
                    let p = &patches[*i as usize];
                    let fits = (0..3).all(|d| q.min[d] <= p.min[d] && p.max[d] <= q.max[d]);
                    if fits && rank[*i as usize] > rank[*j as usize] && around[*i as usize] == NONE {
                        push(&mut inside, *i)?;
                    }
                }
            }
        }
        if inside.is_empty() {
            continue;
        }
        let m = (inside.len() as f64).sqrt().ceil() as usize;
        let column = |p: Vec3| [0, 1].map(|d| step(p[d], q.min[d], q.max[d], m));
        let columns = Cells::new(&inside, m * m, |i| {
            let [x, y] = column(first[i as usize]);
            x + m * y
        })?;
        for (k, t) in members.get(*j as usize).iter().enumerate() {
            if k % 256 == 0 {
                cx.check_cancelled()?;
            }
            let triangle = surface.triangles[*t as usize];
            let (min, max) = bounds(&corners(surface, triangle));
            let (low, high) = (column(min), column(max));
            for y in low[1]..=high[1] {
                for i in (low[0]..=high[0]).flat_map(|x| columns.get(x + m * y)) {
                    odd[*i as usize] ^= is_above(surface, triangle, first[*i as usize]);
                }
            }
        }
        // A point below an odd number of triangles is inside.
        for i in &inside {
            if std::mem::take(&mut odd[*i as usize]) {
                around[*i as usize] = *j;
            }
        }
    }
    Ok(around)
}

/// Lets `t` point directly to its root, which it returns.
fn settle(patch: &mut [u32], turn: &mut [bool], t: u32) -> u32 {
    let (mut top, mut parity) = (t, false);
    while patch[top as usize] != top {
        parity ^= turn[top as usize];
        top = patch[top as usize];
    }
    let mut i = t;
    while patch[i as usize] != top && i != top {
        let (next, own) = (patch[i as usize], turn[i as usize]);
        patch[i as usize] = top;
        turn[i as usize] = parity;
        parity ^= own;
        i = next;
    }
    top
}

/// Whether the vertical line upward from `p` hits the triangle. Two triangles at an edge judge it by the same numbers,
/// so a closed surface is neither hit twice there nor missed.
fn is_above(surface: &Surface, t: [u32; 3], p: Vec3) -> bool {
    let left_of_edge = |a: u32, b: u32| {
        let [a, b] = [a.min(b), a.max(b)].map(|i| surface.points[i as usize]);
        (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
    };
    let hit = left_of_edge(t[0], t[1]) ^ left_of_edge(t[1], t[2]) ^ left_of_edge(t[2], t[0]);
    hit && {
        let [a, b, c] = corners(surface, t).map(|q| sub(q, p));
        let n = cross(sub(b, a), sub(c, a));
        dot(n, a) * n[2] > 0.0
    }
}

/// Fills in how far each edge bends; returns the areas of the triangles.
///
/// A sliver takes the normal of the neighbor behind its longest side. Its own would say nothing and cut a flat face
/// apart.
fn bends(
    surface: &Surface,
    links: &mut [Link],
    points: &[[u32; 2]],
    sides: Option<&[u32]>,
) -> Result<Vec<f64>, JobError> {
    let (min, max) = bounds(&surface.points);
    let far = min.iter().chain(&max).fold(0.0, |m: f64, x| m.max(x.abs()));
    let far = if sides.is_none() { SLIVER_FAR * far } else { 0.0 };
    let least = far.max(SLIVER * length(sub(max, min)));
    let count = surface.triangles.len();
    let mut areas = room_for(count)?;
    let mut normals: Vec<Vec3> = room_for(count)?;
    // For a sliver the corner before its longest side.
    let mut longest: Vec<(u32, u32)> = Vec::new();
    for (t, triangle) in surface.triangles.iter().enumerate() {
        let [a, b, c] = corners(surface, *triangle);
        let edges = [sub(b, a), sub(c, b), sub(a, c)];
        let n = cross(edges[0], edges[1]);
        let double = length(n);
        areas.push(double / 2.0);
        normals.push(if double > 0.0 { scale(n, 1.0 / double) } else { [0.0; 3] });
        let lengths = edges.map(|e| dot(e, e));
        let longest_side = (1..3).fold(0, |m, i| if lengths[i] > lengths[m] { i } else { m });
        if double <= least * lengths[longest_side].sqrt() {
            push(&mut longest, (t as u32, longest_side as u32))?;
        }
    }

    if !longest.is_empty() {
        let mut behind = try_vec(NONE, count)?;
        let mut side = try_vec(NONE, count)?;
        for (t, s) in &longest {
            side[*t as usize] = *s;
        }
        for (link, points) in links.iter().zip(points) {
            let [a, b] = link.triangles;
            for (t, other) in [(a, b), (b, a)] {
                if side[t as usize] != NONE {
                    let (corner, s) = (surface.triangles[t as usize], side[t as usize] as usize);
                    let (p, q) = (corner[s], corner[(s + 1) % 3]);
                    if *points == [p.min(q), p.max(q)] {
                        behind[t as usize] = other;
                    }
                }
            }
        }
        // Slivers may lie side by side: then the first real triangle behind them counts for all. Those that only point
        // at each other keep their own normals.
        const LOST: u32 = NONE - 1;
        let mut path = Vec::new();
        // The sliver whose search came by, LOST if it found nothing.
        let mut seen = try_vec(NONE, count)?;
        for (t, _) in &longest {
            let mut at = *t;
            while at != NONE && side[at as usize] != NONE && seen[at as usize] == NONE {
                seen[at as usize] = *t;
                push(&mut path, at)?;
                at = behind[at as usize];
            }
            let lost = at == NONE || seen[at as usize] == LOST || seen[at as usize] == *t;
            for t in path.drain(..) {
                if lost {
                    seen[t as usize] = LOST;
                } else {
                    normals[t as usize] = normals[at as usize];
                }
            }
        }
    }

    for link in links {
        let [a, b] = link.triangles.map(|t| t as usize);
        if sides.is_none_or(|s| s[a] != s[b]) {
            let d = sub(normals[a], normals[b]);
            link.bend = dot(d, d) as f32;
        }
    }
    Ok(areas)
}

impl Links {
    pub fn faces(&self, angle: f64) -> Result<Faces, JobError> {
        if !(angle > 0.0 && angle <= 180.0) {
            return bad("the angle must be above 0 and at most 180 degrees");
        }
        let chord = 2.0 * sin((BELOW * angle).to_radians() / 2.0);
        let limit = (chord * chord) as f32;
        let count = self.areas.len();
        let mut of_triangle: Vec<u32> = room_for(count)?;
        of_triangle.extend(0..count as u32);
        for link in self.links.iter().filter(|l| l.bend < limit) {
            join(&mut of_triangle, link.triangles[0], link.triangles[1]);
        }
        self.numbered(of_triangle)
    }

    /// The faces somebody else has found: `names` has one for each triangle, in no order.
    pub fn named(&self, names: &[u32]) -> Result<Faces, JobError> {
        let mut first = Table::default();
        let mut of_triangle: Vec<u32> = room_for(names.len())?;
        for (t, name) in names.iter().enumerate() {
            of_triangle.push(number_of(&mut first, *name, t as u32)?);
        }
        self.numbered(of_triangle)
    }

    /// Cuts the faces along their roundings that are finer than cells of `size`, which become faces of their own: a flat
    /// top and the walls it runs into over a small rounding are different faces for a mesh of such cells.
    pub fn without_blends(&self, surface: &Surface, faces: &Faces, size: f64) -> Result<Faces, JobError> {
        /// Radius up to which a rounding counts as one, in cells
        const RADIUS: f64 = 1.0;
        /// Squared, as in [`Link`]: a rounding turns more than 1 degree from triangle to triangle, and 30 degrees in all.
        const STEP: f64 = 3e-4;
        const TURN: f64 = 0.268;
        let count = self.areas.len();
        let same = |link: &&Link| {
            let [a, b] = link.triangles.map(|t| faces.of_triangle[t as usize]);
            a == b
        };
        let mut tight = try_vec(false, count)?;
        for (link, ends) in self.links.iter().zip(&self.points).filter(|(link, _)| same(link)) {
            let [a, b] = ends.map(|p| surface.points[p as usize].map(f64::from));
            let bend = f64::from(link.bend);
            for t in link.triangles.map(|t| t as usize) {
                let height = 2.0 * self.areas[t] / length(sub(b, a));
                tight[t] |= bend > STEP && bend.sqrt() * RADIUS * size > height;
            }
        }
        // A strip has small triangles that bend only at their short sides.
        let long = |t: usize| {
            let [a, b, c] = corners(surface, surface.triangles[t]);
            [sub(b, a), sub(c, b), sub(a, c)]
                .map(length)
                .into_iter()
                .fold(0.0, f64::max)
        };
        for _ in 0..2 {
            let before = tight.clone();
            for link in self.links.iter().filter(same).filter(|l| f64::from(l.bend) <= STEP) {
                let [a, b] = link.triangles.map(|t| t as usize);
                for (t, other) in [(a, b), (b, a)] {
                    tight[other] |= before[t] && !before[other] && long(other) < RADIUS * size;
                }
            }
        }
        let joined = |tight: &[bool]| -> Result<Vec<u32>, JobError> {
            let mut of_triangle: Vec<u32> = room_for(count)?;
            of_triangle.extend(0..count as u32);
            for link in self.links.iter().filter(same) {
                let [a, b] = link.triangles;
                if tight[a as usize] == tight[b as usize] {
                    join(&mut of_triangle, a, b);
                }
            }
            for t in 0..count {
                of_triangle[t] = of_triangle[of_triangle[t] as usize];
            }
            Ok(of_triangle)
        };
        // What does not turn much is no rounding but a part of the face around it.
        let groups = joined(&tight)?;
        let normal = |t: usize| {
            let [a, b, c] = corners(surface, surface.triangles[t]);
            let n = cross(sub(b, a), sub(c, a));
            scale(n, 1.0 / length(n).max(1e-300))
        };
        let mut turns = try_vec(false, count)?;
        // For each group a triangle beside it
        let mut beside = try_vec(NONE, count)?;
        for link in self.links.iter().filter(same) {
            let [a, b] = link.triangles.map(|t| t as usize);
            for (t, other) in [(a, b), (b, a)].into_iter().filter(|(t, _)| tight[*t]) {
                let group = groups[t] as usize;
                if beside[group] == NONE && !tight[other] {
                    beside[group] = other as u32;
                }
            }
        }
        for link in self.links.iter().filter(same) {
            let [a, b] = link.triangles.map(|t| t as usize);
            for (t, other) in [(a, b), (b, a)].into_iter().filter(|(t, _)| tight[*t]) {
                let group = groups[t] as usize;
                if beside[group] != NONE {
                    let d = sub(normal(other), normal(beside[group] as usize));
                    turns[group] |= dot(d, d) > TURN;
                }
            }
        }
        (0..count).for_each(|t| tight[t] &= turns[groups[t] as usize]);
        self.numbered(joined(&tight)?)
    }

    /// Takes for each triangle the smallest one of its face, or one closer to it that leads there.
    fn numbered(&self, mut of_triangle: Vec<u32>) -> Result<Faces, JobError> {
        let count = of_triangle.len();
        // A root is the smallest triangle of its face, so it gets its number before the others ask for it.
        let mut areas: Vec<f64> = Vec::new();
        for t in 0..count {
            let r = of_triangle[t] as usize;
            // Triangles before t hold face numbers already; t itself still points to a triangle.
            of_triangle[t] = if r == t { areas.len() as u32 } else { of_triangle[r] };
            if r == t {
                push(&mut areas, 0.0)?;
            }
            areas[of_triangle[t] as usize] += self.areas[t];
        }
        let mut edges = Vec::new();
        for (link, points) in self.links.iter().zip(&self.points) {
            if of_triangle[link.triangles[0] as usize] != of_triangle[link.triangles[1] as usize] {
                push(&mut edges, *points)?;
            }
        }
        for rim in &self.rims {
            push(&mut edges, *rim)?;
        }
        Ok(Faces {
            of_triangle,
            areas,
            edges,
        })
    }
}
