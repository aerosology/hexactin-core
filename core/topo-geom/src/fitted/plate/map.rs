//! Lays the region out so that the rows become the lines of a grid of unit squares: two coordinates that grow along the
//! two directions of the rows, by 1 for each cell. The region is cut open where the directions turn; across a cut the
//! coordinates are turned as well and differ by whole numbers, so the rows go on. (Bommer, Zimmer, Kobbelt: Mixed-integer
//! quadrangulation, 2009.)

use super::cholesky::{Cholesky, rows};
use super::field::Field;
use super::triangles::{NONE, Triangles};
use super::{Point, across, along, minus, plus, product, times};
use std::collections::BTreeMap;

/// A triangle whose image has less of the area it should have is given more weight.
const LEAST: f64 = 0.08;
const ROUNDS: usize = 12;

pub struct Map {
    /// The two coordinates at the corners of each triangle
    pub at: Vec<[Point; 3]>,
    /// By how many right angles the coordinates turn beyond the edge opposite each corner
    pub turns: Vec<[u8; 3]>,
}

/// Turned by so many right angles, as the coordinates are where the directions are turned the other way.
pub fn turned(turns: u8, [x, y]: Point) -> Point {
    match turns % 4 {
        0 => [x, y],
        1 => [y, -x],
        2 => [-x, -y],
        _ => [-y, x],
    }
}

/// A sum of variables, each with its factor
type Sum = Vec<(u32, f64)>;

fn combined(parts: &[(&Sum, f64)]) -> Sum {
    let mut all: Sum = parts
        .iter()
        .flat_map(|(sum, by)| sum.iter().map(move |(v, x)| (*v, x * by)))
        .collect();
    all.sort_by_key(|(v, _)| *v);
    let mut out: Sum = vec![];
    for (v, x) in all {
        match out.last_mut() {
            Some(last) if last.0 == v => last.1 += x,
            _ => out.push((v, x)),
        }
    }
    out.retain(|(_, x)| x.abs() > 1e-9);
    out
}

/// Variables, some of which have to be whole numbers, and equations between them
#[derive(Default)]
struct Equations {
    is_whole: Vec<bool>,
    /// What a variable is that an equation has replaced
    instead: BTreeMap<u32, Sum>,
}

impl Equations {
    fn variable(&mut self, is_whole: bool) -> u32 {
        self.is_whole.push(is_whole);
        self.is_whole.len() as u32 - 1
    }

    /// The same sum of variables that are left
    fn left(&mut self, sum: &Sum) -> Sum {
        let mut own = sum.clone();
        while own.iter().any(|(v, _)| self.instead.contains_key(v)) {
            let parts: Vec<(Sum, f64)> = own
                .iter()
                .map(|(v, x)| match self.instead.get(v) {
                    Some(sum) => (sum.clone(), *x),
                    None => (vec![(*v, 1.0)], *x),
                })
                .collect();
            own = combined(&parts.iter().map(|(sum, x)| (sum, *x)).collect::<Vec<_>>());
        }
        if let [(v, 1.0)] = sum[..]
            && self.instead.contains_key(&v)
        {
            self.instead.insert(v, own.clone());
        }
        own
    }

    /// None if whole numbers may not do.
    fn is_zero(&mut self, sum: &Sum) -> Option<()> {
        let mut own = self.left(sum);
        if own.is_empty() {
            return Some(());
        }
        // One that need not be whole if there is any, or else one that is a whole multiple of the others.
        let least = own.iter().map(|(_, x)| x.abs()).fold(f64::INFINITY, f64::min);
        let loose = own.iter().rposition(|(v, _)| !self.is_whole[*v as usize]);
        let i = match loose {
            Some(i) => i,
            None if own.iter().all(|(_, x)| (x / least - (x / least).round()).abs() < 1e-9) => {
                own.iter().rposition(|(_, x)| x.abs() <= least)?
            }
            None => return None,
        };
        let (v, by) = own.remove(i);
        self.instead.insert(v, combined(&[(&own, -1.0 / by)]));
        Some(())
    }
}

struct Cuts {
    /// By edge
    is_cut: Vec<bool>,
    /// As in [`Map`]
    turns: Vec<[u8; 3]>,
    /// By point: whether three or five rows meet there
    is_odd: Vec<bool>,
}

/// The edges to cut, so that no way around a hole or around a point where three or five rows meet stays open. Also
/// turns the frames so that they fit across all others, and gives the turns between them.
fn cuts(mesh: &Triangles, field: &Field, frames: &mut [Point]) -> Option<Cuts> {
    let count = frames.len();
    let turn = |t: usize, i: usize| {
        let (next, j) = mesh.beyond(t, i)?;
        let [x, y] = field.turns[next][j];
        let there = product(product(field.frames[t], field.turns[t][i]), [x, -y]);
        let [x, y] = product(field.frames[next], [there[0], -there[1]]);
        let quarters = if x.abs() > y.abs() {
            if x > 0.0 { 0 } else { 2 }
        } else if y > 0.0 {
            1
        } else {
            3
        };
        Some((next, quarters))
    };
    let mut own = vec![NONE; count];
    own[0] = 0;
    let mut is_cut: Vec<bool> = mesh.edges.iter().map(|e| e.sides[1].0 != NONE).collect();
    let mut queue = std::collections::VecDeque::from([0]);
    while let Some(t) = queue.pop_front() {
        for i in 0..3 {
            if let Some((next, quarters)) = turn(t, i)
                && own[next] == NONE
            {
                own[next] = (own[t] + 4 - quarters) % 4;
                is_cut[mesh.edges_of[t][i] as usize] = false;
                queue.push_back(next);
            }
        }
    }
    if own.contains(&NONE) {
        return None;
    }
    for (frame, own) in frames.iter_mut().zip(&own) {
        *frame = turned((4 - *own as u8) % 4, *frame);
    }
    let turns: Vec<[u8; 3]> = (0..count)
        .map(|t| {
            std::array::from_fn(|i| {
                turn(t, i).map_or(0, |(next, quarters)| ((quarters + own[next] + 4 - own[t]) % 4) as u8)
            })
        })
        .collect();

    let mut on_rim = vec![false; mesh.points.len()];
    for e in &mesh.rim {
        mesh.edges[*e as usize]
            .points
            .iter()
            .for_each(|p| on_rim[*p as usize] = true);
    }
    // Three or five rows meet at a point if the turns around it do not add up to none.
    let mut is_odd = vec![false; on_rim.len()];
    let mut done = on_rim.clone();
    for t in 0..count {
        for i in 0..3 {
            let point = mesh.corners[t][i];
            if std::mem::replace(&mut done[point as usize], true) {
                continue;
            }
            let (mut at, mut sum) = (t, 0);
            loop {
                let side = (mesh.corner(at, point)? + 1) % 3;
                sum += turns[at][side];
                at = mesh.beyond(at, side)?.0;
                if at == t {
                    break;
                }
            }
            is_odd[point as usize] = sum % 4 != 0;
        }
    }
    // Cuts that end anywhere else are not needed.
    let mut at_point = vec![vec![]; on_rim.len()];
    for (e, edge) in mesh.edges.iter().enumerate().filter(|(e, _)| is_cut[*e]) {
        edge.points.iter().for_each(|p| at_point[*p as usize].push(e));
    }
    let mut open: Vec<usize> = (0..on_rim.len()).collect();
    while let Some(p) = open.pop() {
        at_point[p].retain(|e| is_cut[*e]);
        if let [e] = at_point[p][..]
            && !on_rim[p]
            && !is_odd[p]
        {
            is_cut[e] = false;
            open.extend(mesh.edges[e].points.map(|p| p as usize));
        }
    }
    Some(Cuts { is_cut, turns, is_odd })
}

/// None if the rows cannot be laid out with cells of this size.
pub fn lay_out(mesh: &Triangles, field: &Field, size: f64) -> Option<Map> {
    let count = mesh.corners.len();
    let mut frames = field.frames.clone();
    let Cuts { is_cut, turns, is_odd } = cuts(mesh, field, &mut frames)?;

    // Corners of triangles at the same point, if no cut lies between them
    let mut same: Vec<u32> = (0..3 * count as u32).collect();
    fn find(same: &mut [u32], mut a: u32) -> u32 {
        while same[a as usize] != a {
            same[a as usize] = same[same[a as usize] as usize];
            a = same[a as usize];
        }
        a
    }
    for (e, edge) in mesh.edges.iter().enumerate() {
        let [(t, i), (next, j)] = edge.sides;
        if next == NONE || is_cut[e] {
            continue;
        }
        let (t, i, next, j) = (t as usize, usize::from(i), next as usize, usize::from(j));
        if turns[t][i] != 0 {
            return None;
        }
        for (a, b) in [(1, 2), (2, 1)] {
            let a = find(&mut same, (3 * t + (i + a) % 3) as u32);
            let b = find(&mut same, (3 * next + (j + b) % 3) as u32);
            same[a.max(b) as usize] = a.min(b);
        }
    }
    let mut equations = Equations::default();
    let mut variables = vec![[NONE; 2]; 3 * count];
    let mut place_of = vec![];
    for t in 0..count {
        for i in 0..3 {
            let own = 3 * t + i;
            let first = find(&mut same, own as u32) as usize;
            if first == own {
                let point = mesh.corners[t][i] as usize;
                variables[own] = [0, 1].map(|_| equations.variable(is_odd[point]));
                place_of.extend([mesh.points[point]; 2]);
            }
            variables[own] = variables[first];
        }
    }
    let one = |v: u32| vec![(v, 1.0)];

    // The rim lies on a line of the grid.
    for (e, way) in mesh.rim.iter().zip(&field.rim) {
        let (t, i) = mesh.edges[*e as usize].sides[0];
        let (t, i) = (t as usize, usize::from(i));
        let own = product(frames[t], field.turns[t][i]);
        let level = usize::from(along(own, *way).abs() > across(own, *way).abs());
        let line = equations.variable(true);
        for k in [1, 2] {
            let point = variables[3 * t + (i + k) % 3][level];
            equations.is_zero(&vec![(point, 1.0), (line, -1.0)])?;
        }
    }
    for (_, edge) in mesh.edges.iter().enumerate().filter(|(e, _)| is_cut[*e]) {
        let [(t, i), (next, j)] = edge.sides.map(|(t, i)| (t as usize, usize::from(i)));
        let shift = [0, 1].map(|_| equations.variable(true));
        for (a, b) in [(1, 2), (2, 1)] {
            let [u, v] = variables[3 * t + (i + a) % 3].map(one);
            let there = variables[3 * next + (j + b) % 3].map(one);
            let minus_of = |sum: &Sum| combined(&[(sum, -1.0)]);
            let here = match turns[t][i] {
                0 => [u, v],
                1 => [v, minus_of(&u)],
                2 => [minus_of(&u), minus_of(&v)],
                _ => [minus_of(&v), u],
            };
            for c in 0..2 {
                equations.is_zero(&combined(&[(&there[c], 1.0), (&here[c], -1.0), (&one(shift[c]), -1.0)]))?;
            }
        }
    }

    // What is left, the loose variables first
    let sums: Vec<[Sum; 2]> = variables.iter().map(|v| v.map(|v| equations.left(&one(v)))).collect();
    let mut number = vec![NONE; equations.is_whole.len()];
    let (mut loose, mut whole) = (vec![], 0);
    for (v, _) in sums.iter().flatten().flatten() {
        if number[*v as usize] == NONE {
            if equations.is_whole[*v as usize] {
                number[*v as usize] = whole;
                whole += 1;
            } else {
                number[*v as usize] = loose.len() as u32;
                loose.push(place_of[*v as usize]);
            }
        }
    }
    let split = |sum: &Sum| -> [Sum; 2] {
        let of = |is_whole: bool| {
            let own = sum.iter().filter(|(v, _)| equations.is_whole[*v as usize] == is_whole);
            own.map(|(v, x)| (number[*v as usize], *x)).collect()
        };
        [of(false), of(true)]
    };
    let sums: Vec<[[Sum; 2]; 2]> = sums.iter().map(|s| [split(&s[0]), split(&s[1])]).collect();
    let system = System {
        mesh,
        frames: &frames,
        size,
        sums: &sums,
        loose: &loose,
        whole: whole as usize,
    };
    let mut weights = vec![1.0; count];
    let mut parts = system.parts(&weights);
    let numbers = system.rounded(&parts);
    let mut at = system.at(&parts, &numbers);
    // Triangles turned over or nearly flat get more weight, with those around them.
    for _ in 0..ROUNDS {
        let mut off = vec![false; count];
        for t in 0..count {
            if system.share(t, &at[t]) < LEAST {
                off[t] = true;
                (0..3)
                    .filter_map(|i| mesh.beyond(t, i))
                    .for_each(|(next, _)| off[next] = true);
            }
        }
        if !off.contains(&true) {
            break;
        }
        for t in (0..count).filter(|t| off[*t]) {
            weights[t] *= 1.0 + system.error(t, &at[t]).min(5.0);
        }
        parts = system.parts(&weights);
        at = system.at(&parts, &numbers);
    }
    (0..count)
        .all(|t| system.share(t, &at[t]) > 0.0)
        .then_some(Map { at, turns })
}

struct System<'a> {
    mesh: &'a Triangles,
    frames: &'a [Point],
    size: f64,
    /// By corner of a triangle and coordinate: loose and whole variables
    sums: &'a [[[Sum; 2]; 2]],
    /// Where they lie
    loose: &'a [Point],
    whole: usize,
}

/// The least squares for given weights
struct Parts {
    solver: Cholesky,
    /// For the loose variables without the whole ones
    right: Vec<[f64; 1]>,
    /// By whole variable: the rows with an entry in its column
    mixed: Vec<Sum>,
    /// Between whole variables
    whole: Vec<Sum>,
    right_whole: Vec<f64>,
}

impl System<'_> {
    fn parts(&self, weights: &[f64]) -> Parts {
        let n = self.loose.len();
        let (mut loose, mut mixed, mut whole) = (vec![], vec![], vec![]);
        let (mut right, mut right_whole) = (vec![[0.0]; n], vec![0.0; self.whole]);
        for (t, frame) in self.frames.iter().enumerate() {
            let (gradients, area) = self.mesh.gradients(t);
            let area = area * weights[t];
            for (c, wanted) in [*frame, [-frame[1], frame[0]]].into_iter().enumerate() {
                for i in 0..3 {
                    let [own, own_whole] = &self.sums[3 * t + i][c];
                    let pull = area * along(gradients[i], wanted) / self.size;
                    own.iter().for_each(|(v, x)| right[*v as usize][0] += x * pull);
                    own_whole.iter().for_each(|(v, x)| right_whole[*v as usize] += x * pull);
                    for j in 0..3 {
                        let stiffness = area * along(gradients[i], gradients[j]);
                        let [other, other_whole] = &self.sums[3 * t + j][c];
                        for (v, x) in own {
                            loose.extend(other.iter().map(|(w, y)| (*v, *w, x * y * stiffness)));
                        }
                        for (v, x) in own_whole {
                            mixed.extend(other.iter().map(|(w, y)| (*v, *w, x * y * stiffness)));
                            whole.extend(other_whole.iter().map(|(w, y)| (*v, *w, x * y * stiffness)));
                        }
                    }
                }
            }
        }
        Parts {
            solver: Cholesky::new(&rows(n, loose), self.loose),
            right,
            mixed: rows(self.whole, mixed),
            whole: rows(self.whole, whole),
            right_whole,
        }
    }

    /// Rounds the whole variables one after another, always the one closest to a whole number, and lets the others follow.
    fn rounded(&self, parts: &Parts) -> Vec<f64> {
        const AT_ONCE: usize = 8;
        let n = self.whole;
        let mut alone = parts.right.clone();
        parts.solver.solve(&mut alone);
        // What the energy is once the loose variables have followed
        let mut matrix = vec![0.0; n * n];
        let mut right = parts.right_whole.clone();
        for (v, row) in parts.whole.iter().enumerate() {
            row.iter().for_each(|(w, x)| matrix[v * n + *w as usize] = *x);
            right[v] -= parts.mixed[v]
                .iter()
                .map(|(i, x)| x * alone[*i as usize][0])
                .sum::<f64>();
        }
        for first in (0..n).step_by(AT_ONCE) {
            let some = first..n.min(first + AT_ONCE);
            let mut columns = vec![[0.0; AT_ONCE]; self.loose.len()];
            for v in some.clone() {
                parts.mixed[v]
                    .iter()
                    .for_each(|(i, x)| columns[*i as usize][v - first] = *x);
            }
            parts.solver.solve(&mut columns);
            for (w, row) in parts.mixed.iter().enumerate() {
                for (i, x) in row {
                    some.clone()
                        .for_each(|v| matrix[w * n + v] -= x * columns[*i as usize][v - first]);
                }
            }
        }
        // The whole region may be shifted along the grid; a little resistance picks one place.
        let mean = (0..n).map(|v| matrix[v * n + v]).sum::<f64>() / n.max(1) as f64;
        (0..n).for_each(|v| matrix[v * n + v] += 1e-8 * mean);
        let mut inverse = inverse(matrix, n);
        let mut x: Vec<f64> = (0..n)
            .map(|v| inverse[v * n..][..n].iter().zip(&right).map(|(a, b)| a * b).sum())
            .collect();
        let mut left: Vec<usize> = (0..n).collect();
        while !left.is_empty() {
            let off = |v: usize| (x[v] - x[v].round()).abs();
            let next = (0..left.len()).fold(0, |m, i| if off(left[i]) < off(left[m]) - 1e-6 { i } else { m });
            let v = left.remove(next);
            let by = (x[v].round() - x[v]) / inverse[v * n + v];
            let column: Vec<f64> = (0..n).map(|w| inverse[w * n + v]).collect();
            for w in &left {
                x[*w] += by * column[*w];
                let share = column[*w] / column[v];
                left.iter().for_each(|u| inverse[*w * n + *u] -= share * column[*u]);
            }
            x[v] = x[v].round();
        }
        x
    }

    fn at(&self, parts: &Parts, numbers: &[f64]) -> Vec<[Point; 3]> {
        let mut loose = parts.right.clone();
        for (row, x) in parts.mixed.iter().zip(numbers) {
            row.iter().for_each(|(i, value)| loose[*i as usize][0] -= value * x);
        }
        parts.solver.solve(&mut loose);
        let value = |[own, whole]: &[Sum; 2]| {
            let own = own.iter().map(|(v, x)| x * loose[*v as usize][0]);
            own.chain(whole.iter().map(|(v, x)| x * numbers[*v as usize]))
                .sum::<f64>()
        };
        let corner = |c: usize| [0, 1].map(|d| value(&self.sums[c][d]));
        (0..self.frames.len())
            .map(|t| std::array::from_fn(|i| corner(3 * t + i)))
            .collect()
    }

    /// The area of the image as a share of what it should be
    fn share(&self, t: usize, at: &[Point; 3]) -> f64 {
        let (_, area) = self.mesh.gradients(t);
        across(minus(at[1], at[0]), minus(at[2], at[0])) * self.size * self.size / (2.0 * area)
    }

    fn error(&self, t: usize, at: &[Point; 3]) -> f64 {
        let (gradients, _) = self.mesh.gradients(t);
        let frame = self.frames[t];
        let off = [0, 1].map(|c| {
            let slope = (0..3).fold([0.0; 2], |sum, i| plus(sum, times(gradients[i], at[i][c] * self.size)));
            let off = minus(slope, [frame, [-frame[1], frame[0]]][c]);
            along(off, off)
        });
        (off[0] + off[1]).sqrt()
    }
}

/// Of a symmetric positive definite matrix
fn inverse(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for k in 0..n {
        let pivot = a[k * n + k];
        let row: Vec<f64> = a[k * n..][..n].to_vec();
        for i in (0..n).filter(|i| *i != k) {
            let by = a[i * n + k] / pivot;
            for j in (0..n).filter(|j| *j != k) {
                a[i * n + j] -= by * row[j];
            }
            a[i * n + k] = -by;
        }
        for j in (0..n).filter(|j| *j != k) {
            a[k * n + j] = row[j] / pivot;
        }
        a[k * n + k] = 1.0 / pivot;
    }
    a
}
