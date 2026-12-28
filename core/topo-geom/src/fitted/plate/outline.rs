//! The outline of a flat part, and of the half of it on one side of a mirror line.

use super::{Point, across, along, minus, plus, times};

/// Loops with the region to their left: counterclockwise, around holes clockwise.
#[derive(Clone, Default)]
pub struct Outline {
    pub points: Vec<Point>,
    /// Whether the rim turns there
    pub is_corner: Vec<bool>,
    /// Where each loop starts, and the end
    pub first: Vec<usize>,
}

/// The nearest place on the rim
#[derive(Clone, Copy)]
pub struct Place {
    pub off: f64,
    pub at: Point,
    pub piece: u32,
    /// Between two corners or around a loop without any
    pub chain: u32,
}

impl Outline {
    pub fn add(&mut self, points: &[Point], is_corner: impl IntoIterator<Item = bool>) {
        if self.first.is_empty() {
            self.first.push(0);
        }
        self.points.extend_from_slice(points);
        self.is_corner.extend(is_corner);
        self.first.push(self.points.len());
    }

    /// `turn` is the cosine of the angle from which on a point is a corner.
    pub fn new(loops: &[Vec<Point>], turn: f64) -> Self {
        let mut own = Self::default();
        for line in loops {
            let n = line.len();
            let corner = |i: usize| {
                let [a, b, c] = [line[(i + n - 1) % n], line[i], line[(i + 1) % n]];
                let (from, to) = (minus(b, a), minus(c, b));
                along(from, to) < turn * (along(from, from) * along(to, to)).sqrt()
            };
            own.add(line, (0..n).map(corner));
        }
        own
    }

    pub fn loops(&self) -> impl Iterator<Item = std::ops::Range<usize>> {
        self.first.windows(2).map(|w| w[0]..w[1])
    }

    /// By their first point
    pub fn pieces(&self) -> impl Iterator<Item = (u32, u32)> {
        self.loops().flat_map(|l| {
            let (start, end) = (l.start, l.end);
            l.map(move |i| (i as u32, if i + 1 == end { start } else { i + 1 } as u32))
        })
    }

    pub fn bounds(&self) -> (Point, Point) {
        let ends = |pick: fn(f64, f64) -> f64, from: f64| {
            let all = self.points.iter();
            all.fold([from; 2], |m, p| [pick(m[0], p[0]), pick(m[1], p[1])])
        };
        (ends(f64::min, f64::INFINITY), ends(f64::max, f64::NEG_INFINITY))
    }

    pub fn area(&self) -> f64 {
        let doubled = |(a, b): (u32, u32)| across(self.points[a as usize], self.points[b as usize]);
        0.5 * self.pieces().map(doubled).sum::<f64>()
    }

    /// Where the rim passes the height `y`, sorted
    pub fn crossed(&self, y: f64) -> Vec<f64> {
        let mut all: Vec<f64> = self
            .pieces()
            .map(|(a, b)| (self.points[a as usize], self.points[b as usize]))
            .filter(|(a, b)| (a[1] > y) != (b[1] > y))
            .map(|(a, b)| a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
            .collect();
        all.sort_by(f64::total_cmp);
        all
    }

    /// Points at about the distance `size` along the same rim, with all of its corners.
    pub fn divided(&self, size: f64) -> Self {
        /// For a loop without a corner
        const LEAST: usize = 12;
        let mut own = Self::default();
        for l in self.loops() {
            let n = l.len();
            let at = |i: usize| self.points[l.start + i % n];
            let corners: Vec<usize> = (0..n).filter(|i| self.is_corner[l.start + i]).collect();
            let starts = if corners.is_empty() { vec![0] } else { corners.clone() };
            let (mut points, mut is_corner) = (vec![], vec![]);
            for (k, from) in starts.iter().enumerate() {
                let to = if k + 1 < starts.len() {
                    starts[k + 1]
                } else {
                    starts[0] + n
                };
                let mut lengths = vec![0.0];
                for i in *from..to {
                    let way = minus(at(i + 1), at(i));
                    lengths.push(lengths[i - from] + along(way, way).sqrt());
                }
                let whole = lengths[to - from];
                let least = if corners.is_empty() { LEAST } else { 1 };
                let count = ((whole / size - 1e-6).ceil() as usize).max(least);
                let mut i = 0;
                for step in 0..count {
                    let place = whole * step as f64 / count as f64;
                    while lengths[i + 1] <= place && i + 1 < to - from {
                        i += 1;
                    }
                    let share = (place - lengths[i]) / (lengths[i + 1] - lengths[i]);
                    let [a, b] = [at(from + i), at(from + i + 1)];
                    points.push(plus(a, times(minus(b, a), share)));
                    is_corner.push(step == 0 && !corners.is_empty());
                }
            }
            own.add(&points, is_corner);
        }
        own
    }

    /// The loops of the part where component `d` is at most `at`.
    pub fn half(&self, d: usize, at: f64) -> Option<Vec<Vec<Point>>> {
        const ON: f64 = 1e-7;
        let (mut whole, mut chains): (Vec<Vec<Point>>, Vec<Vec<Point>>) = (vec![], vec![]);
        for l in self.loops() {
            let points = &self.points[l];
            let n = points.len();
            let off: Vec<f64> = points
                .iter()
                .map(|p| if (p[d] - at).abs() < ON { 0.0 } else { p[d] - at })
                .collect();
            if off.iter().all(|x| *x <= 0.0) {
                whole.push(points.to_vec());
                continue;
            }
            let on_line = |i: usize, j: usize| {
                let mut p = plus(
                    points[i],
                    times(minus(points[j], points[i]), off[i] / (off[i] - off[j])),
                );
                p[d] = at;
                p
            };
            let Some(start) = (0..n).find(|i| off[*i] > 0.0 && off[(i + 1) % n] <= 0.0) else {
                continue;
            };
            let mut chain = vec![];
            for k in start..start + n {
                let (i, j) = (k % n, (k + 1) % n);
                let mut there = points[j];
                if off[j] == 0.0 {
                    there[d] = at;
                }
                match (off[i] > 0.0, off[j] > 0.0) {
                    (true, false) => {
                        chain = if off[j] < 0.0 {
                            vec![on_line(i, j), there]
                        } else {
                            vec![there]
                        };
                    }
                    (false, false) => chain.push(there),
                    (false, true) => {
                        if off[i] < 0.0 {
                            chain.push(on_line(i, j));
                        }
                        if chain.len() > 1 {
                            chains.push(std::mem::take(&mut chain));
                        }
                    }
                    (true, true) => {}
                }
            }
        }
        // Along the line the region begins and ends by turns.
        let mut ends: Vec<(f64, usize, bool)> = vec![];
        for (c, chain) in chains.iter().enumerate() {
            ends.push((chain[0][1 - d], c, false));
            ends.push((chain[chain.len() - 1][1 - d], c, true));
        }
        ends.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut next = vec![usize::MAX; chains.len()];
        for pair in ends.as_chunks::<2>().0 {
            match (pair[0].2, pair[1].2) {
                (true, false) => next[pair[0].1] = pair[1].1,
                (false, true) => next[pair[1].1] = pair[0].1,
                _ => return None,
            }
        }
        let mut done = vec![false; chains.len()];
        for start in 0..chains.len() {
            let (mut line, mut c) = (vec![], start);
            while !std::mem::replace(&mut done[c], true) {
                line.extend_from_slice(&chains[c]);
                c = next[c];
            }
            if !line.is_empty() {
                whole.push(line);
            }
        }
        Some(whole)
    }
}

/// Finds places on the rim that are at most `reach` away.
pub struct Near<'a> {
    outline: &'a Outline,
    pieces: Vec<(u32, u32)>,
    chains: Vec<u32>,
    /// By chain, of the mean circle that it follows around a hole; 0 for others
    radii: Vec<f64>,
    min: Point,
    wide: f64,
    count: [usize; 2],
    boxes: Vec<Vec<u32>>,
}

impl<'a> Near<'a> {
    pub fn new(outline: &'a Outline, reach: f64) -> Self {
        let (min, max) = outline.bounds();
        // Not more than about a million boxes
        let wide = reach.max(1e-3 * (max[0] - min[0]).max(max[1] - min[1]));
        let count = [0, 1].map(|d| ((max[d] - min[d]) / wide) as usize + 1);
        let pieces: Vec<(u32, u32)> = outline.pieces().collect();
        let mut chains = vec![];
        let mut chain = 0;
        for l in outline.loops() {
            let start = chain;
            // Before its first corner a loop is still in its last chain.
            let corners = l.clone().filter(|i| outline.is_corner[*i]).count() as u32;
            let last = start + corners.max(1) - 1;
            let mut own = last;
            for i in l {
                if outline.is_corner[i] {
                    own = if own == last { start } else { own + 1 };
                }
                chains.push(own);
            }
            chain = last + 1;
        }
        // How far each chain turns away from the region, and its length
        let mut bends = vec![(0.0, 0.0); chain as usize];
        for l in outline.loops() {
            for i in l.clone() {
                let next = if i + 1 == l.end { l.start } else { i + 1 };
                let after = if next + 1 == l.end { l.start } else { next + 1 };
                let [a, b, c] = [i, next, after].map(|i| outline.points[i]);
                let (from, to) = (minus(b, a), minus(c, b));
                let bend = &mut bends[chains[i] as usize];
                bend.1 += along(from, from).sqrt();
                if !outline.is_corner[next] {
                    bend.0 -= across(super::unit(from), super::unit(to));
                }
            }
        }
        let radii = bends
            .into_iter()
            .map(|(turn, long)| if turn > 0.3 { long / turn } else { 0.0 });
        let radii = radii.collect();
        let mut near = Self {
            outline,
            pieces,
            chains,
            radii,
            min,
            wide,
            count,
            boxes: vec![vec![]; count[0] * count[1]],
        };
        for (n, (a, b)) in near.pieces.iter().enumerate() {
            let [a, b] = [a, b].map(|p| outline.points[*p as usize]);
            let [low, high] = [f64::min, f64::max].map(|pick| near.of([pick(a[0], b[0]), pick(a[1], b[1])]));
            for j in low[1]..=high[1] {
                for i in low[0]..=high[0] {
                    near.boxes[i + near.count[0] * j].push(n as u32);
                }
            }
        }
        near
    }

    fn of(&self, p: Point) -> [usize; 2] {
        [0, 1].map(|d| (((p[d] - self.min[d]) / self.wide).max(0.0) as usize).min(self.count[d] - 1))
    }

    pub fn radius(&self, chain: u32) -> f64 {
        self.radii[chain as usize]
    }

    fn each(&self, p: Point, within: f64, mut f: impl FnMut(Place)) {
        debug_assert!(within <= self.wide);
        let [low, high] = [-within, within].map(|by| self.of([p[0] + by, p[1] + by]));
        for j in low[1]..=high[1] {
            for i in low[0]..=high[0] {
                for piece in &self.boxes[i + self.count[0] * j] {
                    let (a, b) = self.pieces[*piece as usize];
                    let [a, b] = [a, b].map(|p| self.outline.points[p as usize]);
                    let way = minus(b, a);
                    let share = (along(minus(p, a), way) / along(way, way)).clamp(0.0, 1.0);
                    let at = plus(a, times(way, share));
                    let off = minus(p, at);
                    let off = along(off, off).sqrt();
                    if off <= within {
                        f(Place {
                            off,
                            at,
                            piece: *piece,
                            chain: self.chains[*piece as usize],
                        });
                    }
                }
            }
        }
    }

    pub fn nearest(&self, p: Point, within: f64) -> Option<Place> {
        let mut best: Option<Place> = None;
        self.each(p, within, |place| {
            if best.is_none_or(|b| (place.off, place.piece) < (b.off, b.piece)) {
                best = Some(place);
            }
        });
        best
    }

    /// The nearest place, unless another chain is nearly as close.
    pub fn alone(&self, p: Point, within: f64) -> Option<Place> {
        let best = self.nearest(p, within)?;
        let mut is_alone = true;
        self.each(p, (2.0 * best.off).min(self.wide), |place| {
            is_alone &= place.chain == best.chain
        });
        is_alone.then_some(best)
    }
}
