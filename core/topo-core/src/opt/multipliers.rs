//! How much each of several goals counts in the next design, so that the highest of them becomes as low as possible: the multipliers of
//! "minimize z, where no goal is above z and the limits hold" (Svanberg, MMA and GCMMA, KTH Stockholm 2007, section 1). Its dual has
//! only one unknown for each goal and limit. It is solved by Newton's method with a barrier (Boyd and Vandenberghe, Convex
//! Optimization, Cambridge 2004, sections 10.2 and 11.3).

use super::asymptotes::DEAREST;
use crate::pool::Pool;
use crate::vector::sums_of;

/// The barrier by the highest goal: at the start, where it ends, and the factor between.
const BARRIER: f64 = 1e-1;
const LAST_BARRIER: f64 = 1e-8;
const SMALLER: f64 = 0.03;
/// What another step may still gain in the end, by the barrier. Otherwise two runs that only differ by rounding soon differ by far more.
const LEFT: f64 = 1e-16;
/// Share of the way to zero, or to [`DEAREST`], that a multiplier goes at most in one step.
const TOWARDS_THE_END: f64 = 0.9;
const MOST_STEPS: usize = 100;
const MOST_HALVINGS: usize = 30;

/// A density between its asymptotes, and where it may go.
#[derive(Clone, Copy)]
pub struct Place {
    pub x: f64,
    pub low: f64,
    pub high: f64,
    pub from: f64,
    pub to: f64,
}

impl Place {
    /// The density with the least p / (high - y) + q / (y - low), for factors by the squares of the distances of `x`.
    pub fn best(&self, p: f64, q: f64) -> f64 {
        let up = (self.high - self.x) * p.sqrt();
        let down = (self.x - self.low) * q.sqrt();
        let best = (up * self.low + down * self.high) / (up + down);
        let best = if best > self.from { best } else { self.from };
        if best < self.to { best } else { self.to }
    }
}

pub struct Balance<'a> {
    /// What the goals are now. None is below 0.
    pub goals: &'a [f64],
    /// How far each limited quantity is above its limit
    pub excess: &'a [f64],
    pub place: &'a (dyn Fn(usize) -> Place + Sync),
    /// Writes p and q of a cell, as in [`Place::best`], for each goal and then each limit. Their sums over the cells change the goals
    /// by the number of cells.
    pub factors: &'a (dyn Fn(usize, &mut [[f64; 2]]) + Sync),
}

/// With the design that is best for some multipliers
struct Answer {
    /// Each goal, and how far each quantity is above its limit
    values: Vec<f64>,
    /// How each of them falls with each multiplier, row by row
    reaction: Vec<f64>,
}

impl Balance<'_> {
    /// Of the goals, above 0 and together 1, and of the limits, from 0 to [`DEAREST`].
    pub fn multipliers(&self, pool: &Pool, cells: usize) -> (Vec<f64>, Vec<f64>) {
        let count = self.goals.len();
        let highest = self.goals.iter().copied().fold(0.0, f64::max);
        let (mut multipliers, limits) = (vec![1.0 / count as f64; count], vec![1.0; self.excess.len()]);
        if !(highest > 0.0 && highest < f64::INFINITY) {
            return (multipliers, limits);
        }
        multipliers.extend(limits);
        let size = multipliers.len();
        let is_limit = |j: usize| j >= count;
        // To DEAREST, not taken from the multiplier: close to it the difference would only be rounding, and the steps would never get small.
        let mut left: Vec<f64> = (0..size)
            .map(|j| {
                if is_limit(j) {
                    DEAREST - multipliers[j]
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let mut now = self.answer(pool, cells, &multipliers);
        let mut barrier = BARRIER * highest;
        for _ in 0..MOST_STEPS {
            let uphill = |at: &[f64], left: &[f64], values: &[f64]| -> Vec<f64> {
                (0..size)
                    .map(|j| values[j] + barrier / at[j] - barrier / left[j])
                    .collect()
            };
            let slope = uphill(&multipliers, &left, &now.values);
            let mut matrix = now.reaction.clone();
            for (j, (x, left)) in multipliers.iter().zip(&left).enumerate() {
                let bent = |distance: f64| barrier / (distance * distance);
                matrix[j * size + j] += bent(*x) + bent(*left);
            }
            // The goals keep their total: the one that counts most takes what the others give. Without that, all multipliers together could grow
            // and nothing would change, which the matrix shows only as rounding.
            let most = (1..count).fold(0, |most, j| if multipliers[j] > multipliers[most] { j } else { most });
            let others: Vec<usize> = (0..size).filter(|j| *j != most).collect();
            let taken = |j: usize| if is_limit(j) { 0.0 } else { 1.0 };
            let of = |j: usize, k: usize| {
                let [j_gives, k_gives] = [j, k].map(taken);
                matrix[j * size + k] - j_gives * matrix[most * size + k] - k_gives * matrix[j * size + most]
                    + j_gives * k_gives * matrix[most * size + most]
            };
            let reduced = others.iter().flat_map(|j| others.iter().map(|k| of(*j, *k))).collect();
            let found = solved(
                reduced,
                others.iter().map(|j| slope[*j] - taken(*j) * slope[most]).collect(),
            );
            let mut step = vec![0.0; size];
            for (j, found) in others.into_iter().zip(found) {
                step[j] = found;
                step[most] -= taken(j) * found;
            }
            let gain = dot(&slope, &step);
            if !gain.is_finite() {
                break;
            }
            let is_last = barrier <= LAST_BARRIER * highest;
            if is_last && gain <= LEFT * barrier {
                break;
            }
            if !is_last && gain <= barrier {
                barrier *= SMALLER;
                continue;
            }
            let room = |((x, left), step): ((&f64, &f64), &f64)| match *step {
                step if step < 0.0 => -TOWARDS_THE_END * x / step,
                step if step > 0.0 => TOWARDS_THE_END * left / step,
                _ => 1.0,
            };
            let mut length = multipliers.iter().zip(&left).zip(&step).map(room).fold(1.0, f64::min);
            for halvings in 0.. {
                let moved = |from: &[f64], length: f64| -> Vec<f64> {
                    from.iter().zip(&step).map(|(x, step)| x + length * step).collect()
                };
                let (next, next_left) = (moved(&multipliers, length), moved(&left, -length));
                let there = self.answer(pool, cells, &next);
                // Still uphill, or not far beyond the top
                if halvings == MOST_HALVINGS || dot(&uphill(&next, &next_left, &there.values), &step) >= -gain / 2.0 {
                    (multipliers, left, now) = (next, next_left, there);
                    break;
                }
                length /= 2.0;
            }
        }
        let limits = multipliers.split_off(count);
        let all: f64 = multipliers.iter().sum();
        multipliers.iter_mut().for_each(|x| *x /= all);
        (multipliers, limits)
    }

    fn answer(&self, pool: &Pool, cells: usize, multipliers: &[f64]) -> Answer {
        let size = multipliers.len();
        let mut sums = sums_of(pool, cells, size + size * size, |piece, sums| {
            let (values, reaction) = sums.split_at_mut(size);
            let mut factors = vec![[0.0; 2]; size];
            let mut slopes = vec![0.0; size];
            for cell in piece {
                let at = (self.place)(cell);
                (self.factors)(cell, &mut factors);
                let [mut p, mut q] = [0.0; 2];
                for ([own_p, own_q], multiplier) in factors.iter().zip(multipliers) {
                    p += multiplier * own_p;
                    q += multiplier * own_q;
                }
                let best = at.best(p, q);
                let (step, above, below) = (best - at.x, at.high - best, best - at.low);
                let (up, down) = ((at.high - at.x) / above, (at.x - at.low) / below);
                let gives_way = best > at.from && best < at.to;
                let bend = 2.0 * (p * up * up / above + q * down * down / below);
                for (j, [p, q]) in factors.iter().enumerate() {
                    values[j] += (p * up - q * down) * step;
                    if gives_way {
                        slopes[j] = p * up * up - q * down * down;
                        for k in 0..=j {
                            reaction[j * size + k] += slopes[j] * slopes[k] / bend;
                        }
                    }
                }
            }
        });
        sums.iter_mut().for_each(|sum| *sum /= cells as f64);
        let mut reaction = sums.split_off(size);
        for j in 0..size {
            for k in 0..j {
                reaction[k * size + j] = reaction[j * size + k];
            }
        }
        let present = self.goals.iter().chain(self.excess);
        sums.iter_mut().zip(present).for_each(|(sum, now)| *sum += now);
        Answer { values: sums, reaction }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// For a symmetric positive definite matrix, by elimination
fn solved(mut matrix: Vec<f64>, mut right: Vec<f64>) -> Vec<f64> {
    let size = right.len();
    for j in 0..size {
        for row in j + 1..size {
            let factor = matrix[row * size + j] / matrix[j * size + j];
            for k in j..size {
                matrix[row * size + k] -= factor * matrix[j * size + k];
            }
            right[row] -= factor * right[j];
        }
    }
    for j in (0..size).rev() {
        let known: f64 = (j + 1..size).map(|k| matrix[j * size + k] * right[k]).sum();
        right[j] = (right[j] - known) / matrix[j * size + j];
    }
    right
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::NativePool;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    /// Each goal Σ loss / x, and a volume that may not grow. A goal as high as the others for the best design counts.
    #[test]
    fn the_shares_make_the_highest_goal_least() {
        let losses = [[3.0, 1.0, 1.0, 2.0], [1.2, 1.5, 3.4, 1.75], [0.1, 0.2, 0.1, 0.1]];
        let cells = 4 * 3000;
        let design = |cell: usize| [0.4, 0.5, 0.6, 0.5][cell % 4];
        let place = |cell| {
            let x = design(cell);
            Place {
                x,
                low: x - 0.3,
                high: x + 0.5,
                from: x - 0.1,
                to: x + 0.1,
            }
        };
        let goals = losses.map(|loss| (0..4).map(|n| loss[n] / design(n)).sum::<f64>() / 4.0);
        let of = |cell: usize, loss: &[f64; 4]| [0.0, loss[cell % 4] / design(cell).powi(2)];
        let calls = AtomicUsize::new(0);
        let factors = |cell: usize, factors: &mut [[f64; 2]]| {
            calls.fetch_add(1, Relaxed);
            for (to, loss) in factors.iter_mut().zip(&losses) {
                *to = of(cell, loss);
            }
            factors[3..].copy_from_slice(&[[1.0, 0.0], [0.0; 2]]);
        };
        // The highest goal by its approximation, with the multiplier of the volume by bisection
        let highest = |excess: f64, share: f64| {
            let all = [share, 1.0 - share, 0.0];
            let (mut low, mut high) = (0.0f64, 1e3);
            let mut found = 0.0;
            for _ in 0..80 {
                let price = 0.5 * (low + high);
                let mut sums = [goals[0], goals[1], 0.0];
                for cell in 0..4 {
                    let at = place(cell);
                    let own = [0, 1].map(|n| of(cell, &losses[n])[1]);
                    let y = at.best(price, all[0] * own[0] + all[1] * own[1]);
                    let (up, down) = (0.5 / (at.high - y), 0.3 / (y - at.low));
                    (0..2).for_each(|n| sums[n] -= own[n] * down * (y - at.x) / 4.0);
                    sums[2] += up * (y - at.x);
                }
                if sums[2] / 4.0 + excess > 0.0 {
                    low = price
                } else {
                    high = price
                }
                found = f64::max(sums[0], sums[1]);
            }
            found
        };
        for excess in [0.0, 0.05, -0.02] {
            let balance = Balance {
                goals: &goals,
                excess: &[excess, -1.0],
                place: &place,
                factors: &factors,
            };
            calls.store(0, Relaxed);
            let found = balance.multipliers(&NativePool::new(3).unwrap(), cells);
            let rounds = calls.load(Relaxed) / cells;
            assert!(rounds < 40, "{rounds}");
            assert_eq!(found, balance.multipliers(&Pool::new(), cells));
            let (shares, _) = found;
            assert!(
                (shares.iter().sum::<f64>() - 1.0).abs() < 1e-12 && shares[2] < 1e-5,
                "{shares:?}"
            );
            let best = highest(excess, shares[0]);
            for other in [0.0, 0.25, 0.5, 0.75, 1.0, shares[0] - 1e-3, shares[0] + 1e-3] {
                assert!(best < highest(excess, other), "{excess} {other} {shares:?}");
            }
        }
    }

    /// The stiffest design with a volume and two stresses, each of which falls with other cells. One iteration changes each by at most 0.1.
    #[test]
    fn a_limit_out_of_reach_takes_no_more_steps() {
        let cells = 4 * 500;
        let place = |_| Place {
            x: 0.5,
            low: 0.2,
            high: 0.9,
            from: 0.4,
            to: 0.6,
        };
        let falls = [[0.8, 0.5, 0.1, 0.2], [0.1, 0.3, 0.9, 0.4]];
        let calls = AtomicUsize::new(0);
        let factors = |cell: usize, factors: &mut [[f64; 2]]| {
            calls.fetch_add(1, Relaxed);
            let scatter = 1.0 + 0.3 * (cell as f64 / cells as f64);
            factors[..2].copy_from_slice(&[[0.001, scatter + 0.001], [1.0, 0.0]]);
            for (to, falls) in factors[2..].iter_mut().zip(&falls) {
                *to = [0.0, falls[cell % 4] * scatter];
            }
        };
        for (excess, is_missed) in [
            ([0.01, 0.01, -0.02], [false, true, false]),
            ([-0.2, 0.3, 0.0], [false, true, false]),
            ([0.3, 0.3, 0.3], [true; 3]),
        ] {
            let balance = Balance {
                goals: &[1.0],
                excess: &excess,
                place: &place,
                factors: &factors,
            };
            calls.store(0, Relaxed);
            let (_, limits) = balance.multipliers(&Pool::new(), cells);
            let rounds = calls.load(Relaxed) / cells;
            assert!(rounds < 50, "{excess:?} {rounds}");
            let at_the_end = limits.iter().map(|x| *x > 0.999 * DEAREST);
            assert!(at_the_end.eq(is_missed), "{excess:?} {limits:?}");
        }
    }

    #[test]
    fn a_goal_of_nothing_counts_like_the_others() {
        let place = |_| Place {
            x: 0.5,
            low: 0.0,
            high: 1.0,
            from: 0.4,
            to: 0.6,
        };
        let balance = Balance {
            goals: &[0.0, 0.0],
            excess: &[0.0, -1.0],
            place: &place,
            factors: &|_, factors| factors.fill([1.0, 1.0]),
        };
        assert_eq!(balance.multipliers(&Pool::new(), 8).0, [0.5, 0.5]);
    }
}
