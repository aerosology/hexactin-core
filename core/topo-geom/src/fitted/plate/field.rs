//! The directions of the rows: along the rim, and as even as possible in between.
//!
//! Directions that differ by a right angle are the same for a row, so what is computed is the fourth power of a
//! direction as a complex number (Viertel and Osting: An approach to quad meshing based on harmonic cross-valued maps and
//! the Ginzburg-Landau theory, 2019). Where it turns around once, four rows cannot meet: three or five do.

use super::cholesky::{Cholesky, rows};
use super::outline::Near;
use super::triangles::{NONE, Triangles};
use super::{Point, along, less, minus, plus, product, root, times, unit};

/// Rows beside the rim that follow it, so that three or five rows meet beyond them.
const ROWS: f64 = 2.5;
/// Around a hole they reach at least this share of its radius: closer to it the rows would be squeezed too much.
const AROUND: f64 = 0.35;
/// Below this angle between two pieces of the rim no cell would fit into the corner. The cosine of 55 degrees.
const SHARP: f64 = 0.57;
/// The directions beside such a corner are bent up to where it is as wide as so many cells.
const BENT: f64 = 3.0;
/// In hundredths of the part: far enough for a hole with a third of its width
const REACH: f64 = 12.0;
const ROUNDS: usize = 20;

pub struct Field {
    /// One of the four directions in each triangle
    pub frames: Vec<Point>,
    /// The turn from there to one of the directions on the edge opposite each corner, less than half a right angle
    pub turns: Vec<[Point; 3]>,
    /// The direction on each piece of the rim. It is that of the rim except beside a sharp corner.
    pub rim: Vec<Point>,
}

fn fourth(a: Point) -> Point {
    let square = product(a, a);
    product(square, square)
}

/// How far [`directions`] looks for places on the rim
pub fn reach(size: f64) -> f64 {
    (2.0 * ROWS * size).max(REACH)
}

/// The direction of each piece of the rim, bent beside sharp corners as if they had a right angle; whether it is bent.
fn along_rim(
    mesh: &Triangles,
    loops: &[std::ops::Range<usize>],
    is_corner: &[bool],
    size: f64,
) -> (Vec<Point>, Vec<bool>) {
    let mut rim = vec![[0.0; 2]; mesh.rim.len()];
    for l in loops {
        for i in l.clone() {
            let next = if i + 1 == l.end { l.start } else { i + 1 };
            rim[i] = unit(minus(mesh.points[next], mesh.points[i]));
        }
    }
    let straight = rim.clone();
    let mut bent = vec![false; rim.len()];
    for l in loops {
        let n = l.len();
        for i in l.clone().filter(|i| is_corner[*i]) {
            let before = l.start + (i - l.start + n - 1) % n;
            let (from, to) = (straight[before], straight[i]);
            // The angle in the part, from the piece after the corner to the one before
            let angle = product(times(from, -1.0), [to[0], -to[1]]);
            if angle[0] < SHARP || angle[1] < 0.0 {
                continue;
            }
            let wide = root(angle)[1] * 2.0;
            // Half of what is missing to a right angle
            let half = root(product([0.0, 1.0], [angle[0], -angle[1]]));
            for (way, turn) in [(n - 1, half), (1, [half[0], -half[1]])] {
                let mut at = if way == 1 { i - l.start } else { before - l.start };
                let mut gone = 0.0;
                while gone * wide < BENT * size {
                    let share = 1.0 - gone * wide / (BENT * size);
                    let piece = minus(mesh.points[l.start + (at + 1) % n], mesh.points[l.start + at]);
                    gone += along(piece, piece).sqrt();
                    let turn = unit(plus(times(turn, share), [1.0 - share, 0.0]));
                    rim[l.start + at] = product(straight[l.start + at], turn);
                    bent[l.start + at] = true;
                    at = (at + way) % n;
                    // The next corner has its own directions.
                    if is_corner[l.start + if way == 1 { at } else { (at + 1) % n }] {
                        break;
                    }
                }
            }
        }
    }
    (rim, bent)
}

/// `size` is that of the cells; `near` finds places on the rim up to [`reach`] away.
pub fn directions(
    mesh: &Triangles,
    near: &Near<'_>,
    loops: &[std::ops::Range<usize>],
    is_corner: &[bool],
    size: f64,
) -> Field {
    let reach = reach(size);
    let (rim, bent) = along_rim(mesh, loops, is_corner, size);
    let mut value: Vec<Option<Point>> = vec![None; mesh.edges.len()];
    for (edge, value) in mesh.edges.iter().zip(&mut value) {
        let [a, b] = edge.points.map(|p| mesh.points[p as usize]);
        let middle = times(plus(a, b), 0.5);
        if let Some(place) = near.alone(middle, 0.5 * reach)
            && place.off > 0.0
            && place.off < (ROWS * size).max(AROUND * near.radius(place.chain))
            && !bent[place.piece as usize]
        {
            let [x, y] = less(minus(middle, place.at), place.off);
            *value = Some(fourth([-y, x]));
        }
    }
    for (edge, way) in mesh.rim.iter().zip(&rim) {
        value[*edge as usize] = Some(fourth(*way));
    }

    // Linear elements with their unknowns in the middles of the edges
    let mut free = vec![NONE; value.len()];
    let mut places = vec![];
    for (e, _) in value.iter().enumerate().filter(|(_, v)| v.is_none()) {
        free[e] = places.len() as u32;
        let [a, b] = mesh.edges[e].points.map(|p| mesh.points[p as usize]);
        places.push(plus(a, b));
    }
    let n = places.len();
    let (mut entries, mut mass, mut held) = (vec![], vec![0.0; n], vec![[0.0; 2]; n]);
    let mut whole = 0.0;
    for (t, edges) in mesh.edges_of.iter().enumerate() {
        let (gradients, area) = mesh.gradients(t);
        whole += area;
        for (i, e) in edges.iter().enumerate().filter(|(_, e)| free[**e as usize] != NONE) {
            let own = free[*e as usize];
            mass[own as usize] += area / 3.0;
            for (j, other) in edges.iter().enumerate() {
                let stiffness = 4.0 * area * along(gradients[i], gradients[j]);
                match value[*other as usize] {
                    Some(value) => {
                        let to = &mut held[own as usize];
                        *to = minus(*to, times(value, stiffness));
                    }
                    None => entries.push((own, free[*other as usize], stiffness)),
                }
            }
        }
    }
    let matrix = rows(n, entries);
    let mut x = held.clone();
    Cholesky::new(&matrix, &places).solve(&mut x);
    // Spreads the directions and brings them back to length 1 by turns, over shorter and shorter ways.
    let mut time = 2e-3 * whole;
    for _ in 0..3 {
        let mut step = matrix.clone();
        for (i, row) in step.iter_mut().enumerate() {
            row.iter_mut().for_each(|(j, value)| {
                *value *= time;
                if *j as usize == i {
                    *value += mass[i];
                }
            });
        }
        let step = Cholesky::new(&step, &places);
        for _ in 0..ROUNDS {
            for (x, (mass, held)) in x.iter_mut().zip(mass.iter().zip(&held)) {
                *x = plus(times(unit(*x), *mass), times(*held, time));
            }
            step.solve(&mut x);
        }
        time /= 4.0;
    }
    let value: Vec<Point> = value
        .iter()
        .zip(&free)
        .map(|(value, free)| value.unwrap_or_else(|| unit(x[*free as usize])))
        .collect();
    let (mut frames, mut turns) = (vec![], vec![]);
    for edges in &mesh.edges_of {
        let at = edges.map(|e| value[e as usize]);
        let mean = unit(plus(at[0], plus(at[1], at[2])));
        frames.push(root(root(mean)));
        turns.push(at.map(|v| root(root(product(v, [mean[0], -mean[1]])))));
    }
    Field { frames, turns, rim }
}
