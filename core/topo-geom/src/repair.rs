//! Mends the surface of a part: doubled triangles, flaps, seams, holes, and edges at which pieces touch.
//!
//! What has no clear answer stays as it is, and the report names it.

use crate::memory::{Table, number_of, push, room_for};
use crate::surface::{measure, sides_by_edge};
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::weld::{join, root};
use crate::{Repair, Surface};
use topo_core::job::{Context, JobError, try_vec};

/// How far apart, as a share of the part's diagonal, two rims are still one seam and a rim still lies in a plane.
const SEAM: f64 = 1e-4;
/// Points around a hole. The time to fill it grows with the third power: a second at this number.
const MOST_AROUND: usize = 1000;
/// What the shape of a triangle weighs against area, as a share of the squared length around the hole. So of many ways
/// to fill a flat hole one with few narrow triangles wins.
const NARROW: f64 = 1e-9;
/// Sheets at an edge closer than this lie on each other. A right angle counts as 1.
const SAME_ANGLE: f64 = 1e-5;
/// A surface with less volume than this share of area times diagonal is a sheet, not a part.
const SHEET: f64 = 1e-6;

const NONE: u32 = u32::MAX;

/// Goes on after [`drop_doubled`], once the triangles face one way where that is possible. `tags` has one value per
/// triangle or none at all; those of a hole are new.
pub fn repair(
    surface: &mut Surface,
    tags: &mut Vec<u32>,
    doubled: usize,
    cx: &Context<'_>,
) -> Result<Repair, JobError> {
    let (min, max) = bounds(&surface.points);
    let diagonal = length(sub(max, min));
    let near = SEAM * diagonal;
    let mut done = Repair {
        removed: doubled,
        ..Repair::default()
    };
    done.joined = join_seams(surface, near)?;
    cx.check_cancelled()?;
    done.removed += drop_flaps(surface, tags)?;
    cx.check_cancelled()?;
    fill_holes(surface, tags, near, diagonal, &mut done, cx)?;
    cx.check_cancelled()?;
    separate(surface, tags, &mut done)?;
    compact(surface, &mut done.places)?;
    Ok(done)
}

const fn key(a: u32, b: u32) -> u64 {
    if a < b {
        (a as u64) << 32 | b as u64
    } else {
        (b as u64) << 32 | a as u64
    }
}

const fn ends(key: u64) -> [u32; 2] {
    [(key >> 32) as u32, key as u32]
}

fn has_edge(sides: &[(u64, u32)], a: u32, b: u32) -> bool {
    let at = sides.partition_point(|(k, _)| *k < key(a, b));
    sides.get(at).is_some_and(|(k, _)| *k == key(a, b))
}

/// Removes the triangles with `true`; returns how many.
fn remove(surface: &mut Surface, tags: &mut Vec<u32>, gone: &[bool]) -> usize {
    let count = gone.iter().filter(|g| **g).count();
    let mut stays = gone.iter().map(|g| !g);
    surface.triangles.retain(|_| stays.next().unwrap_or(true));
    let mut stays = gone.iter().map(|g| !g);
    tags.retain(|_| stays.next().unwrap_or(true));
    count
}

/// Of equal triangles one stays. Two that face each other enclose nothing: both go, and what was on either side is one. None and no
/// change if nothing would be left.
/// Comes before any triangle is turned: next to a hole a copy would be turned against its original.
pub fn drop_doubled(surface: &mut Surface, tags: &mut Vec<u32>) -> Result<Option<usize>, JobError> {
    let mut all: Vec<([u32; 3], u32, bool)> = room_for(surface.triangles.len())?;
    for (t, corners) in surface.triangles.iter().enumerate() {
        let [a, b, c] = *corners;
        let mut sorted = *corners;
        sorted.sort_unstable();
        all.push((sorted, t as u32, (a < b) ^ (b < c) ^ (c < a)));
    }
    all.sort_unstable();
    let mut gone = try_vec(false, all.len())?;
    for same in all.chunk_by(|a, b| a.0 == b.0).filter(|same| same.len() > 1) {
        let ahead = same.iter().filter(|(_, _, way)| *way).count();
        let stays = if 2 * ahead == same.len() {
            None
        } else {
            same.iter().find(|(_, _, way)| *way == (2 * ahead > same.len()))
        };
        for (_, t, _) in same {
            gone[*t as usize] = stays.is_none_or(|(_, s, _)| s != t);
        }
    }
    if gone.iter().all(|g| *g) {
        return Ok(None);
    }
    Ok(Some(remove(surface, tags, &gone)))
}

/// Joins points of open edges that are each other's nearest, closer than `near` and than half of the edges there.
fn join_seams(surface: &mut Surface, near: f64) -> Result<usize, JobError> {
    let mut joined = 0;
    loop {
        let sides = sides_by_edge(&surface.triangles)?;
        // The shortest open edge at each point, infinite at those that have none.
        let mut room = try_vec(f64::INFINITY, surface.points.len())?;
        let mut rim = Vec::new();
        for edge in sides.chunk_by(|a, b| a.0 == b.0).filter(|edge| edge.len() == 1) {
            let [a, b] = ends(edge[0].0);
            let long = length(sub(surface.points[a as usize], surface.points[b as usize]));
            for p in [a, b] {
                if room[p as usize] == f64::INFINITY {
                    push(&mut rim, p)?;
                }
                room[p as usize] = room[p as usize].min(long);
            }
        }
        let (min, _) = bounds(&surface.points);
        let cell = |p: u32| [0, 1, 2].map(|d| ((surface.points[p as usize][d] - min[d]) / near) as u32 + 1);
        // The points of a cell as a chain, from the last one back.
        let mut last = Table::default();
        let mut before = try_vec(NONE, surface.points.len())?;
        for p in &rim {
            let first = number_of(&mut last, cell(*p), *p)?;
            if first != *p {
                before[*p as usize] = before[first as usize];
                before[first as usize] = *p;
            }
        }
        let mut nearest = try_vec(NONE, surface.points.len())?;
        for p in &rim {
            let at = surface.points[*p as usize];
            let mut best = (near, at);
            let home = cell(*p);
            for n in 0..27 {
                let mut q = last
                    .get(&[home[0] + n % 3 - 1, home[1] + n / 3 % 3 - 1, home[2] + n / 9 - 1])
                    .copied()
                    .unwrap_or(NONE);
                while q != NONE {
                    let there = surface.points[q as usize];
                    let away = length(sub(there, at));
                    let fits = 2.0 * away <= room[*p as usize].min(room[q as usize]);
                    // The smaller point wins a tie, so the order of the file does not matter.
                    let better = away < best.0 || (away == best.0 && there < best.1);
                    if q != *p && fits && better && !has_edge(&sides, *p, q) {
                        best = (away, there);
                        nearest[*p as usize] = q;
                    }
                    q = before[q as usize];
                }
            }
        }
        let mut to: Vec<u32> = room_for(surface.points.len())?;
        to.extend(0..surface.points.len() as u32);
        let mut now = 0;
        for p in &rim {
            let q = nearest[*p as usize];
            if q != NONE && nearest[q as usize] == *p && surface.points[*p as usize] < surface.points[q as usize] {
                to[q as usize] = *p;
                now += 1;
            }
        }
        if now == 0 {
            return Ok(joined);
        }
        joined += now;
        for p in surface.triangles.as_flattened_mut() {
            *p = to[*p as usize];
        }
    }
}

/// Removes sheets that hang on a surface by one side and end in the open. Without them, the edges there have two
/// triangles.
fn drop_flaps(surface: &mut Surface, tags: &mut Vec<u32>) -> Result<usize, JobError> {
    let count = surface.triangles.len();
    let sides = sides_by_edge(&surface.triangles)?;
    let edges = || sides.chunk_by(|a, b| a.0 == b.0);
    let mut patch: Vec<u32> = room_for(count)?;
    patch.extend(0..count as u32);
    for edge in edges().filter(|edge| edge.len() == 2) {
        join(&mut patch, edge[0].1 / 3, edge[1].1 / 3);
    }
    let mut open: Vec<(u32, u32)> = Vec::new();
    for edge in edges().filter(|edge| edge.len() == 1) {
        let of = root(&mut patch, edge[0].1 / 3);
        for p in ends(edge[0].0) {
            push(&mut open, (of, p))?;
        }
    }
    open.sort_unstable();
    let mut is_flap = try_vec(false, count)?;
    let mut attached = Vec::new();
    for edge in edges().filter(|edge| edge.len() > 2) {
        let mut of = [NONE; 3];
        for (i, (_, h)) in edge.iter().enumerate() {
            let r = root(&mut patch, h / 3);
            is_flap[r as usize] |= ends(edge[0].0).iter().any(|p| open.binary_search(&(r, *p)).is_ok());
            if edge.len() == 3 {
                of[i] = r;
            }
        }
        if edge.len() == 3 {
            push(&mut attached, of)?;
        }
    }
    // At another number of triangles, or with two flaps at one edge, it is open which ones are too many.
    let mut unclear = try_vec(false, count)?;
    for edge in edges().filter(|edge| edge.len() > 3) {
        for (_, h) in edge {
            unclear[root(&mut patch, h / 3) as usize] = true;
        }
    }
    for of in &attached {
        if of.iter().filter(|r| is_flap[**r as usize]).count() > 1 {
            of.iter().for_each(|r| unclear[*r as usize] = true);
        }
    }
    let mut gone = try_vec(false, count)?;
    for (t, gone) in gone.iter_mut().enumerate() {
        let r = root(&mut patch, t as u32) as usize;
        *gone = is_flap[r] && !unclear[r];
    }
    Ok(remove(surface, tags, &gone))
}

/// Triangles and their area.
type Filling = (Vec<[u32; 3]>, f64);

/// The way around a hole, with the material of the filling on its left.
struct Loop {
    around: Vec<u32>,
    /// Twice the area, along the normal.
    area: Vec3,
    is_flat: bool,
}

impl Loop {
    fn new(around: Vec<u32>, points: &[Vec3], near: f64) -> Self {
        let at = |i: usize| sub(points[around[i % around.len()] as usize], points[around[0] as usize]);
        let area = (1..around.len()).fold([0.0; 3], |sum, i| add(sum, cross(at(i), at(i + 1))));
        let size = length(area);
        let is_flat = size > 0.0 && (0..around.len()).all(|i| dot(at(i), area).abs() <= near * size);
        Self { around, area, is_flat }
    }

    /// Whether `other` lies in the same plane and inside.
    fn is_around(&self, other: &Self, points: &[Vec3], near: f64) -> bool {
        let size = length(self.area);
        let p = points[other.around[0] as usize];
        let is_level =
            |q: &u32| dot(sub(points[*q as usize], points[self.around[0] as usize]), self.area).abs() <= near * size;
        if !self.is_flat || !other.is_flat || !other.around.iter().all(is_level) {
            return false;
        }
        // Seen along the axis closest to the normal.
        let n = self.area.map(f64::abs);
        let [u, v] = if n[0] >= n[1] && n[0] >= n[2] {
            [1, 2]
        } else if n[1] >= n[2] {
            [2, 0]
        } else {
            [0, 1]
        };
        let mut inside = false;
        for i in 0..self.around.len() {
            let [a, b] = [i, i + 1].map(|i| points[self.around[i % self.around.len()] as usize]);
            inside ^= (a[v] > p[v]) != (b[v] > p[v]) && p[u] < a[u] + (p[v] - a[v]) / (b[v] - a[v]) * (b[u] - a[u]);
        }
        inside
    }
}

/// All ways along open edges that come back without passing a point twice.
fn loops(surface: &Surface, sides: &[(u64, u32)], near: f64) -> Result<Vec<Loop>, JobError> {
    let mut steps: Vec<[u32; 2]> = Vec::new();
    for edge in sides.chunk_by(|a, b| a.0 == b.0).filter(|edge| edge.len() == 1) {
        let (t, c) = (edge[0].1 as usize / 3, edge[0].1 as usize % 3);
        // The filling runs along the edge the other way than its triangle.
        push(&mut steps, [surface.triangles[t][(c + 1) % 3], surface.triangles[t][c]])?;
    }
    steps.sort_unstable();
    let mut used = try_vec(false, steps.len())?;
    let mut place = try_vec(NONE, surface.points.len())?;
    let mut found = Vec::new();
    let mut path: Vec<u32> = Vec::new();
    for start in 0..steps.len() {
        if used[start] {
            continue;
        }
        let mut at = steps[start][0];
        loop {
            if place[at as usize] != NONE {
                let around: Vec<u32> = path.drain(place[at as usize] as usize..).collect();
                around.iter().for_each(|p| place[*p as usize] = NONE);
                push(&mut found, Loop::new(around, &surface.points, near))?;
            }
            place[at as usize] = path.len() as u32;
            push(&mut path, at)?;
            let first = steps.partition_point(|s| s[0] < at);
            let Some(next) = (first..steps.len())
                .take_while(|i| steps[*i][0] == at)
                .find(|i| !used[*i])
            else {
                break;
            };
            used[next] = true;
            at = steps[next][1];
        }
        path.drain(..).for_each(|p| place[p as usize] = NONE);
    }
    Ok(found)
}

fn fill_holes(
    surface: &mut Surface,
    tags: &mut Vec<u32>,
    near: f64,
    diagonal: f64,
    done: &mut Repair,
    cx: &Context<'_>,
) -> Result<(), JobError> {
    let sides = sides_by_edge(&surface.triangles)?;
    let mut loops = loops(surface, &sides, near)?;
    loops.sort_by(|a, b| length(b.area).total_cmp(&length(a.area)));
    // A missing face with a hole in it has a rim inside its rim that runs the other way; both are one filling.
    // `outer`: the loop whose filling leaves this one out, itself for all others.
    let mut outer: Vec<usize> = Vec::new();
    for (i, inner) in loops.iter().enumerate() {
        cx.check_cancelled()?;
        let around = (0..i).rev().find(|j| loops[*j].is_around(inner, &surface.points, near));
        let leaves_out = around.filter(|j| outer[*j] == *j && dot(loops[*j].area, inner.area) < 0.0);
        push(&mut outer, leaves_out.unwrap_or(i))?;
    }

    let before = surface.triangles.len();
    let mut filled = Repair::default();
    let mut tag = tags.iter().max().map_or(0, |most| most + 1);
    for (i, rim) in loops.iter().enumerate().filter(|(i, _)| outer[*i] == *i) {
        let inside: Vec<&Loop> = (i + 1..loops.len())
            .filter(|j| outer[*j] == i)
            .map(|j| &loops[j])
            .collect();
        let length_around = |l: &Loop| -> f64 {
            let at = |i: usize| surface.points[l.around[i % l.around.len()] as usize];
            (0..l.around.len()).map(|i| length(sub(at(i + 1), at(i)))).sum()
        };
        let long = length_around(rim) + inside.iter().map(|l| length_around(l)).sum::<f64>();
        let net = (length(rim.area) - inside.iter().map(|l| length(l.area)).sum::<f64>()) / 2.0;
        let Some((triangles, area)) = fill(rim, &inside, &surface.points, &sides, cx)? else {
            continue;
        };
        // More than the area of a flat hole means a filling that folds over itself.
        if rim.is_flat && area > 1.001 * net + near * long {
            continue;
        }
        if area > near * long {
            filled.holes += 1;
            filled.hole_area += area;
        } else {
            filled.cracks += 1;
        }
        for l in inside.iter().chain([&rim]) {
            for i in 0..l.around.len() {
                push(&mut filled.places, [l.around[i], l.around[(i + 1) % l.around.len()]])?;
            }
        }
        for triangle in triangles {
            push(&mut surface.triangles, triangle)?;
            if tags.len() + 1 == surface.triangles.len() {
                push(tags, tag)?;
            }
        }
        tag += 1;
    }
    let (area, volume) = measure(surface);
    if surface.triangles.len() > before && volume.abs() <= SHEET * area * diagonal {
        surface.triangles.truncate(before);
        tags.truncate(before);
        return Ok(());
    }
    done.holes = filled.holes;
    done.cracks = filled.cracks;
    done.hole_area = filled.hole_area;
    done.places = filled.places;
    Ok(())
}

/// The triangles with the least area between the rims, and that area. None if there are too many points, or no way
/// without an edge that the surface has already.
fn fill(
    rim: &Loop,
    inside: &[&Loop],
    points: &[Vec3],
    sides: &[(u64, u32)],
    cx: &Context<'_>,
) -> Result<Option<Filling>, JobError> {
    let n = rim.around.len() + inside.iter().map(|l| l.around.len() + 2).sum::<usize>();
    if n > MOST_AROUND {
        return Ok(None);
    }
    // Bridges lead to the rims inside and back, so that a single way goes around everything.
    let mut way = rim.around.clone();
    let mut bridges = Vec::new();
    let mut left: Vec<&Loop> = inside.to_vec();
    while !left.is_empty() {
        let mut best = (f64::INFINITY, 0, 0, 0);
        for (l, inner) in left.iter().enumerate() {
            for (j, q) in inner.around.iter().enumerate() {
                for (i, p) in way.iter().enumerate() {
                    let away = length(sub(points[*p as usize], points[*q as usize]));
                    if away < best.0 {
                        best = (away, l, i, j);
                    }
                }
            }
        }
        let (_, l, i, j) = best;
        let inner = &left.swap_remove(l).around;
        bridges.push(key(way[i], inner[j]));
        let detour: Vec<u32> = inner[j..].iter().chain(&inner[..=j]).copied().chain([way[i]]).collect();
        way.splice(i + 1..i + 1, detour);
    }

    let long: f64 = way
        .windows(2)
        .map(|w| length(sub(points[w[1] as usize], points[w[0] as usize])))
        .sum();
    let narrow_cost = NARROW * long * long;
    // The least cost to fill between i and j along the way, and the corner of the triangle at that side.
    let mut cost = try_vec(f64::INFINITY, n * n)?;
    let mut corner = try_vec(NONE, n * n)?;
    for i in 1..n {
        cost[(i - 1) * n + i] = 0.0;
    }
    for wide in 2..n {
        cx.check_cancelled()?;
        for i in 0..n - wide {
            let j = i + wide;
            let is_last = wide == n - 1;
            if !is_last
                && (way[i] == way[j] || has_edge(sides, way[i], way[j]) || bridges.contains(&key(way[i], way[j])))
            {
                continue;
            }
            let [a, b] = [i, j].map(|i| points[way[i] as usize]);
            let side = sub(b, a);
            let mut best = (f64::INFINITY, NONE);
            for k in i + 1..j {
                let so_far = cost[i * n + k] + cost[k * n + j];
                if so_far >= best.0 {
                    continue;
                }
                let (to, on) = (sub(points[way[k] as usize], a), sub(points[way[k] as usize], b));
                let area = length(cross(side, to)) / 2.0;
                let around = dot(side, side) + dot(to, to) + dot(on, on);
                let narrow = around / (area + 1e-3 * around);
                let sum = so_far + area + narrow_cost * narrow;
                if sum < best.0 {
                    best = (sum, k as u32);
                }
            }
            (cost[i * n + j], corner[i * n + j]) = best;
        }
    }
    if cost[n - 1] == f64::INFINITY {
        return Ok(None);
    }
    let mut triangles = room_for(n - 2)?;
    let mut area = 0.0;
    let mut open = vec![(0, n - 1)];
    while let Some((i, j)) = open.pop() {
        if j - i < 2 {
            continue;
        }
        let k = corner[i * n + j] as usize;
        let [a, b, c] = [i, k, j].map(|i| points[way[i] as usize]);
        area += length(cross(sub(b, a), sub(c, a))) / 2.0;
        triangles.push([way[i], way[k], way[j]]);
        open.push((i, k));
        open.push((k, j));
    }
    Ok(Some((triangles, area)))
}

/// Pairs the triangles at each edge that has more than two so that every pair has solid between it, and gives each pair
/// a point of its own in the middle of the edge. The shape stays the same.
fn separate(surface: &mut Surface, tags: &mut Vec<u32>, done: &mut Repair) -> Result<(), JobError> {
    let sides = sides_by_edge(&surface.triangles)?;
    // Side number and the new point on it.
    let mut middle: Vec<(u32, u32)> = Vec::new();
    for edge in sides.chunk_by(|a, b| a.0 == b.0).filter(|edge| edge.len() > 2) {
        let [a, b] = ends(edge[0].0);
        let Some(pairs) = pairs_at(surface, [a, b], edge)? else {
            continue;
        };
        let half = scale(add(surface.points[a as usize], surface.points[b as usize]), 0.5);
        for pair in pairs {
            let new = surface.points.len() as u32;
            push(&mut surface.points, half)?;
            for h in pair {
                push(&mut middle, (h, new))?;
            }
            for p in [a, b] {
                push(&mut done.places, [p, new])?;
            }
        }
        done.separated += 1;
    }
    middle.sort_unstable();
    for sides in middle.chunk_by(|a, b| a.0 / 3 == b.0 / 3) {
        let t = sides[0].0 as usize / 3;
        // Turned so that the sides with a new point come first.
        let first = match sides {
            [(h, _)] => h % 3,
            [(g, _), (h, _)] if g % 3 == 0 && h % 3 == 2 => 2,
            _ => sides[0].0 % 3,
        };
        let [a, b, c] = [0, 1, 2].map(|i| surface.triangles[t][(first as usize + i) % 3]);
        let on = |i: u32| {
            let side = (first + i) % 3;
            sides.iter().find(|(h, _)| h % 3 == side).map_or(NONE, |(_, p)| *p)
        };
        let (ab, bc, ca) = (on(0), on(1), on(2));
        let new: &[[u32; 3]] = match sides.len() {
            1 => &[[a, ab, c], [ab, b, c]],
            2 => &[[ab, b, bc], [a, ab, bc], [a, bc, c]],
            _ => &[[ab, bc, ca], [a, ab, ca], [ab, b, bc], [bc, c, ca]],
        };
        surface.triangles[t] = new[0];
        for triangle in &new[1..] {
            push(&mut surface.triangles, *triangle)?;
            if let Some(tag) = tags.get(t).copied() {
                push(tags, tag)?;
            }
        }
    }
    Ok(())
}

/// None if as many triangles do not face each way.
fn pairs_at(surface: &Surface, [a, b]: [u32; 2], edge: &[(u64, u32)]) -> Result<Option<Vec<[u32; 2]>>, JobError> {
    let start = surface.points[a as usize];
    let axis = sub(surface.points[b as usize], start);
    let axis = scale(axis, 1.0 / length(axis));
    let outward = |h: u32| {
        let apex = surface.triangles[h as usize / 3][(h as usize + 2) % 3];
        let d = sub(surface.points[apex as usize], start);
        let d = sub(d, scale(axis, dot(d, axis)));
        scale(d, 1.0 / length(d).max(f64::MIN_POSITIVE))
    };
    let zero = outward(edge[0].1);
    let up = cross(axis, zero);
    // Around the edge counterclockwise: the angle, whether solid begins there, and the side.
    let mut around: Vec<(f64, bool, u32)> = Vec::new();
    for (_, h) in edge {
        let d = outward(*h);
        let (x, y) = (dot(d, zero), dot(d, up));
        let part = y / (x.abs() + y.abs()).max(f64::MIN_POSITIVE);
        // Grows with the angle, from 0 to 4 for a full turn.
        let turn = if x < 0.0 {
            2.0 - part
        } else if y < 0.0 {
            4.0 + part
        } else {
            part
        };
        let turn = if turn > 4.0 - SAME_ANGLE { 0.0 } else { turn };
        let begins = surface.triangles[*h as usize / 3][*h as usize % 3] == b;
        push(&mut around, (turn, begins, *h))?;
    }
    if 2 * around.iter().filter(|(_, begins, _)| *begins).count() != around.len() {
        return Ok(None);
    }
    around.sort_by(|p, q| p.0.total_cmp(&q.0));
    // Of sheets that lie on each other, those at which solid ends come first: two bodies touch there.
    for same in around.chunk_by_mut(|p, q| q.0 - p.0 < SAME_ANGLE) {
        same.sort_by_key(|(_, begins, _)| *begins);
    }
    // Starts where the fewest solids are open, so none ends before it begins.
    let (mut open, mut least, mut first) = (0, 0, 0);
    for (i, (_, begins, _)) in around.iter().enumerate() {
        open += if *begins { 1 } else { -1 };
        if open < least {
            (least, first) = (open, i + 1);
        }
    }
    around.rotate_left(first);
    let (mut begun, mut pairs) = (Vec::new(), Vec::new());
    for (_, begins, h) in around {
        if begins {
            push(&mut begun, h)?;
        } else if let Some(g) = begun.pop() {
            push(&mut pairs, [g, h])?;
        }
    }
    Ok(Some(pairs))
}

/// Leaves out points without a triangle.
fn compact(surface: &mut Surface, places: &mut [[u32; 2]]) -> Result<(), JobError> {
    let mut number = try_vec(NONE, surface.points.len())?;
    let mut points = room_for(surface.points.len())?;
    for p in surface.triangles.as_flattened_mut() {
        let new = &mut number[*p as usize];
        if *new == NONE {
            *new = points.len() as u32;
            points.push(surface.points[*p as usize]);
        }
        *p = *new;
    }
    for p in places.as_flattened_mut() {
        *p = number[*p as usize];
    }
    surface.points = points;
    Ok(())
}
