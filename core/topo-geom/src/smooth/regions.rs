//! The surface around each grid point of a layout.

use super::quads::{Level, Site, agreeing, meeting};
use crate::Surface;
use crate::vector::{Vec3, add, length, scale, sub};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use topo_core::job::{Context, JobError, try_collect};

/// Of the area of a grid cell: a smaller region joins one beside it.
const SMALL: f64 = 0.15;
/// A region reaches no farther than this from its middle, in sides of a grid cell.
const WIDE: f64 = 1.5;
/// Rounds that cut regions in two
const CUTS: usize = 12;

fn root(first: &mut [u32], p: u32) -> u32 {
    let mut at = p;
    while first[at as usize] != at {
        first[at as usize] = first[first[at as usize] as usize];
        at = first[at as usize];
    }
    at
}

/// For each point the region it belongs to, by the lowest number of a point there
pub fn regions(
    surface: &Surface,
    level: &Level,
    along: &[Vec3],
    origins: &[Vec3],
    size: f64,
    cx: &Context<'_>,
) -> Result<Vec<u32>, JobError> {
    let count = level.points.len();
    let mut first: Vec<u32> = try_collect((0..count).map(|p| p as u32))?;
    let site = |p: usize, along: Vec3| Site {
        point: level.points[p],
        normal: level.normals[p],
        along,
        origin: origins[p],
    };
    for p in 0..count {
        for (q, _) in level.around(p).iter().filter(|(q, _)| *q as usize > p) {
            let q = *q as usize;
            let (a, b) = agreeing(along[p], level.normals[p], along[q], level.normals[q]);
            let (i, j) = meeting(site(p, a), site(q, b), size);
            if i == j {
                let (r, s) = (root(&mut first, p as u32), root(&mut first, q as u32));
                first[r.max(s) as usize] = r.min(s);
            }
        }
    }
    // Regions too small, and those with fewer than three around them, join the one they share most with.
    loop {
        cx.check_cancelled()?;
        let labels: Vec<u32> = try_collect((0..count).map(|p| p as u32))?;
        let labels: Vec<u32> = labels.into_iter().map(|p| root(&mut first, p)).collect();
        let mut area = BTreeMap::<u32, f64>::new();
        let mut shared = BTreeMap::<u32, BTreeMap<u32, f64>>::new();
        let mut meets = BTreeMap::<u32, usize>::new();
        for p in 0..count {
            *area.entry(labels[p]).or_default() += level.areas[p];
            for (q, _) in level.around(p).iter().filter(|(q, _)| labels[*q as usize] != labels[p]) {
                *shared
                    .entry(labels[p])
                    .or_default()
                    .entry(labels[*q as usize])
                    .or_default() += 1.0;
            }
        }
        for t in &surface.triangles {
            let [a, b, c] = t.map(|p| labels[p as usize]);
            if a != b && b != c && c != a {
                [a, b, c].iter().for_each(|r| *meets.entry(*r).or_default() += 1);
            }
        }
        let mut is_done = true;
        let mut changed = BTreeSet::new();
        let mut small: Vec<(f64, u32)> = area.iter().map(|(r, a)| (*a, *r)).collect();
        small.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (own, r) in small {
            let few = meets.get(&r).copied().unwrap_or(0) < 3;
            if !few && own >= SMALL * size * size {
                continue;
            }
            let Some(beside) = shared.get(&r) else { continue };
            let most = beside
                .iter()
                .fold((0.0, r), |m, (s, n)| if *n > m.0 { (*n, *s) } else { m });
            if !changed.contains(&r) && !changed.contains(&most.1) {
                changed.extend([r, most.1]);
                first[r.max(most.1) as usize] = r.min(most.1);
                is_done = false;
            }
        }
        if is_done {
            return Ok(labels);
        }
    }
}

/// Cuts regions in two until each is a disk with at least three around it, no two of them meet in more than one line, and none is too wide. Otherwise the layout would not be
/// closed there, or leave out a thin fin that lies within one region. Gives the new ones.
pub fn cut(
    surface: &Surface,
    level: &Level,
    labels: &mut [u32],
    size: f64,
    cx: &Context<'_>,
) -> Result<BTreeSet<u32>, JobError> {
    let mut new = BTreeSet::new();
    for _ in 0..CUTS {
        cx.check_cancelled()?;
        let mut members = BTreeMap::<u32, Vec<u32>>::new();
        for (p, label) in labels.iter().enumerate() {
            members.entry(*label).or_default().push(p as u32);
        }
        // Points less edges and more triangles
        let mut euler: BTreeMap<u32, i64> = members.iter().map(|(r, of)| (*r, of.len() as i64)).collect();
        let mut count = |p: usize, by: i64| *euler.entry(labels[p]).or_default() += by;
        for p in 0..labels.len() {
            let inner = level.around(p).iter().filter(|(q, _)| *q as usize > p);
            count(
                p,
                -(inner.filter(|(q, _)| labels[*q as usize] == labels[p]).count() as i64),
            );
        }
        let mut bad = BTreeSet::new();
        let mut ways = BTreeSet::new();
        let mut meets = BTreeMap::<u32, usize>::new();
        for t in &surface.triangles {
            let [a, b, c] = t.map(|p| labels[p as usize]);
            if a == b && b == c {
                count(t[0] as usize, 1);
            } else if a != b && b != c && c != a {
                [a, b, c].iter().for_each(|r| *meets.entry(*r).or_default() += 1);
                for way in [(a, b), (b, c), (c, a)] {
                    if !ways.insert(way) {
                        bad.extend([way.0, way.1]);
                    }
                }
            }
        }
        bad.extend(euler.iter().filter(|(_, e)| **e != 1).map(|(r, _)| *r));
        // Two halves of a small body meet in a ring, which is no edge of a layout.
        bad.extend(members.keys().filter(|r| meets.get(r).is_none_or(|n| *n < 3)));
        let at = |p: &u32| level.points[*p as usize];
        let farthest = |of: &[u32], from: Vec3| {
            of.iter().fold((0.0, of[0]), |m, p| {
                let off = length(sub(at(p), from));
                if off > m.0 { (off, *p) } else { m }
            })
        };
        let middle = |of: &[u32]| {
            scale(
                of.iter().fold([0.0; 3], |sum, p| add(sum, at(p))),
                1.0 / of.len() as f64,
            )
        };
        let wide = members
            .iter()
            .filter(|(_, of)| farthest(of, middle(of)).0 > WIDE * size);
        bad.extend(wide.map(|(r, _)| *r));
        bad.retain(|r| members[r].len() > 1);
        if bad.is_empty() {
            break;
        }
        for r in bad {
            let of = &members[&r];
            let (_, one) = farthest(of, middle(of));
            let (_, other) = farthest(of, at(&one));
            // Each point joins the one of both that is fewer edges away.
            let mut next = VecDeque::from([(one, one), (other, other)]);
            let mut first = BTreeMap::new();
            while let Some((p, from)) = next.pop_front() {
                if first.contains_key(&p) {
                    continue;
                }
                first.insert(p, from);
                let beside = level
                    .around(p as usize)
                    .iter()
                    .filter(|(q, _)| labels[*q as usize] == r);
                next.extend(beside.map(|(q, _)| (*q, from)));
            }
            let parts = [one, other].map(|from| {
                first
                    .iter()
                    .filter(|(_, f)| **f == from)
                    .map(|(p, _)| *p)
                    .collect::<Vec<u32>>()
            });
            for part in parts {
                if let Some(label) = part.first() {
                    part.iter().for_each(|p| labels[*p as usize] = *label);
                    new.insert(*label);
                }
            }
        }
    }
    Ok(new)
}
