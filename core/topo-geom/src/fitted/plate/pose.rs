//! Coordinates for the outline of a plate that hardly depend on where the plate lies, on its turn and on the order of
//! its points. Where two ways to place the rows are as good as each other, the same one is then taken every time.

use super::{Point, across, along, minus, plus, root, times, unit};
use topo_core::math::powi;

/// What is smaller than this share counts as zero, so that the last digits do not decide.
const NOTHING: f64 = 1e-4;

/// The mean of `value` over the length of the rim
fn mean(loops: &[Vec<Point>], value: impl Fn(Point) -> f64) -> f64 {
    let (mut sum, mut long) = (0.0, 0.0);
    for l in loops {
        for (a, b) in l.iter().zip(l.iter().cycle().skip(1)) {
            let side = minus(*b, *a);
            let length = along(side, side).sqrt();
            sum += length * value(times(plus(*a, *b), 0.5));
            long += length;
        }
    }
    sum / long
}

fn middle(loops: &[Vec<Point>]) -> Point {
    [0, 1].map(|d| mean(loops, |p| p[d]))
}

/// Directions in which a mirror plane may lie: the longest one of the outline, and those to the holes.
pub fn directions(loops: &[Vec<Point>]) -> Vec<Point> {
    let middle = middle(loops);
    let square = |d: usize, e: usize| mean(loops, |p| (p[d] - middle[d]) * (p[e] - middle[e]));
    let (xx, yy, xy) = (square(0, 0), square(1, 1), square(0, 1));
    let size = xx + yy;
    let doubled = [xx - yy, 2.0 * xy];
    let mut all = vec![];
    if along(doubled, doubled).sqrt() > NOTHING * size {
        all.push(root(unit(doubled)));
    }
    for l in loops {
        let to = minus(self::middle(std::slice::from_ref(l)), middle);
        if along(to, to) > NOTHING * size {
            all.push(unit(to));
        }
    }
    all
}

/// How the coordinates of a plate follow from those along two directions.
pub struct Pose {
    /// The old direction of each new one
    pub from: [usize; 2],
    pub sign: [f64; 2],
    /// In the new directions
    pub middle: Point,
    /// Whether it is now seen from the other side.
    pub turned_over: bool,
}

impl Pose {
    /// The longer direction comes first, and in both the side with the longer way out is the positive one.
    pub fn new(loops: &[Vec<Point>]) -> Self {
        let middle = middle(loops);
        let square = [0, 1].map(|d| mean(loops, |p| powi(p[d] - middle[d], 2)));
        let is_swapped = square[1] > square[0] * (1.0 + NOTHING);
        let from = if is_swapped { [1, 0] } else { [0, 1] };
        let sign = from.map(|d| {
            let cube = mean(loops, |p| powi(p[d] - middle[d], 3));
            if cube < -NOTHING * square[d] * square[d].sqrt() {
                -1.0
            } else {
                1.0
            }
        });
        Self {
            from,
            sign,
            middle: [0, 1].map(|d| sign[d] * middle[from[d]]),
            turned_over: is_swapped != (sign[0] * sign[1] < 0.0),
        }
    }

    /// The loops in the new coordinates, the largest first, each from the same point on
    pub fn place(&self, loops: &[Vec<Point>]) -> Vec<Vec<Point>> {
        let to = |p: &Point| [0, 1].map(|d| self.sign[d] * p[self.from[d]] - self.middle[d]);
        let mut placed: Vec<(f64, Vec<Point>)> = loops
            .iter()
            .map(|l| {
                let mut l: Vec<Point> = l.iter().map(to).collect();
                if self.turned_over {
                    l.reverse();
                }
                // An odd direction, so that hardly two points are as far along it.
                let far = |p: &Point| p[0] + 0.381966 * p[1];
                let first = (0..l.len()).max_by(|i, j| far(&l[*i]).total_cmp(&far(&l[*j])));
                l.rotate_left(first.unwrap_or(0));
                let area = l.iter().zip(l.iter().cycle().skip(1)).map(|(a, b)| across(*a, *b));
                // Holes of the same size in the order of that direction
                (area.sum::<f64>() + 1e-3 * far(&l[0]), l)
            })
            .collect();
        placed.sort_by(|a, b| b.0.total_cmp(&a.0));
        placed.into_iter().map(|(_, l)| l).collect()
    }
}
