//! The method of moving asymptotes, for all that the optimality criteria cannot treat, `mma_optimizer` in FEniTop's `optimize.py` (Svanberg,
//! <https://doi.org/10.1002/nme.1620240207>).
//!
//! Each update minimizes a convex approximation of the goal under approximations of the limits, where every density has
//! terms p / (high - x) + q / (x - low) of its own. For given multipliers of the limits the best density follows from a
//! formula, so only the multipliers are searched. Of several goals the highest is to become small: [`Balance`] finds how
//! much each of them counts, and the multipliers of more than two limits.

use super::criteria::bounds;
use super::multipliers::{Balance, Place};
use crate::job::{JobError, try_vec};
use crate::pool::Pool;
use crate::problem::Zone;
use crate::vector::{change, largest, sum, sums};

/// The asymptotes start this far from a density, by the range of its bounds…
pub const START: f64 = 0.5;
/// …move away while it keeps its direction, come closer when it turns…
const AWAY: f64 = 1.2;
const CLOSER: f64 = 0.7;
/// …and stay within these distances.
const NEAREST: f64 = 0.002;
const FARTHEST: f64 = 1.0;
/// For the highest of several goals: a bracket settled in about half the iterations with it. A single goal that is mostly weight got worse.
const FARTHEST_OF_SEVERAL: f64 = 10.0;
/// A density keeps this share of its distance to an asymptote.
const KEPT: f64 = 0.1;
/// Keeps the approximation of a goal that does not depend on a density convex.
const CONVEX: f64 = 1e-6;
/// Curves the approximation on the side where the goal would not, by its derivative.
const CURVED: f64 = 1e-3;
/// A density that has moved by less, by the distance between its asymptotes, is at rest: the difference of two derivatives is
/// then only rounding.
const MOVED: f64 = 1e-7;
/// The same as [`CURVED`] for such a density. It leads to a step just large enough to show the curvature again.
const CURVED_AT_REST: f64 = 1e5;
/// The largest multiplier, for a goal with the mean derivative 1: from there on a limit is missed, as it must be when
/// no design within the move limit meets it.
pub const DEAREST: f64 = 1000.0;

/// The arrays an update keeps for the next one: the design before, the one before that, and both asymptotes.
pub const KEPT_ARRAYS: usize = 4;
/// With [`Curvature::Fitted`] also the derivatives of each goal at the design before, times the number of cells, so that a
/// finer grid can go on with them.
pub const fn kept_if_fitted(goals: usize) -> usize {
    KEPT_ARRAYS + goals
}

/// Whether what an update has `kept` has a design between its asymptotes. The optimizer that versions up to 1.10.0 had for a limited stress with
/// load cases kept as many numbers of another meaning.
pub fn enclose(kept: &[f64], cells: usize) -> bool {
    let array = |n: usize| &kept[n * cells..(n + 1) * cells];
    let pairs = array(2).iter().zip(array(3));
    array(0).iter().zip(pairs).all(|(x, (low, high))| low < x && x < high)
}

/// What is to become small, with its derivative.
#[derive(Clone, Copy)]
pub struct Goal<'a> {
    /// Only matters beside other goals or more than two limits.
    pub value: f64,
    pub change: &'a [f64],
}

/// One value per cell in each slice.
pub struct Update<'a> {
    /// The highest of them counts.
    pub goals: &'a [Goal<'a>],
    /// Of the limited quantities, by their limits. At least two
    pub limited: &'a [&'a [f64]],
    /// How far each is above its limit, by the limit. -1 if there is none.
    pub excess: &'a [f64],
    pub zones: &'a [Zone],
    pub move_limit: f64,
    /// From 1. The first two start new asymptotes, and a later one without any.
    pub iteration: usize,
    /// Of the approximation of the goal.
    pub curvature: Curvature,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Curvature {
    /// Little more than what the asymptotes give.
    Least,
    /// The approximation also has the derivatives at the design before, where there is one like that with a minimum
    /// (Bruyneel and Duysinx, <https://doi.org/10.1007/s00158-004-0484-y>, equation 9). Not if that was `anew` another goal.
    Fitted { anew: bool },
}

struct Term {
    at: Place,
    /// Factors of 1 / (high - x) and 1 / (x - low), by the squares of these distances now: of the goal, then of the
    /// limits.
    p: [f64; 3],
    q: [f64; 3],
}

impl Term {
    fn best(&self, [a, b]: [f64; 2]) -> f64 {
        let all = |[goal, first, second]: [f64; 3]| goal + a * first + b * second;
        self.at.best(all(self.p), all(self.q))
    }

    /// What the best density adds to both limited quantities, and its derivatives with respect to the multipliers: of
    /// the first by the first, of the first by the second, and of the second by the second.
    fn added(&self, multipliers: [f64; 2]) -> [f64; 5] {
        let best = self.best(multipliers);
        let Place { x, low, high, from, to } = self.at;
        let (step, above, below) = (best - x, high - best, best - low);
        let (up, down) = ((high - x) / above, (x - low) / below);
        let [first, second] = [1, 2].map(|i| (self.p[i] * up - self.q[i] * down) * step);
        if best <= from || best >= to {
            return [first, second, 0.0, 0.0, 0.0];
        }
        let slope = |i: usize| self.p[i] * up * up - self.q[i] * down * down;
        let bend = |i: usize| 2.0 * (self.p[i] * up * up / above + self.q[i] * down * down / below);
        let bend = bend(0) + multipliers[0] * bend(1) + multipliers[1] * bend(2);
        let [a, b] = [slope(1), slope(2)];
        [first, second, -a * a / bend, -a * b / bend, -b * b / bend]
    }
}

impl Update<'_> {
    /// Returns the largest change. `kept` is empty before the first update.
    pub fn apply(self, pool: &Pool, design: &mut [f64], kept: &mut Vec<f64>) -> Result<f64, JobError> {
        let (len, goals) = (design.len(), self.goals);
        let starts = kept.is_empty() || self.iteration < 3;
        let fits = !kept.is_empty() && self.curvature == Curvature::Fitted { anew: false };
        if kept.is_empty() {
            *kept = try_vec(0.0, KEPT_ARRAYS * len)?;
            kept[..len].copy_from_slice(design);
        }
        let with_goals = kept_if_fitted(goals.len()) * len;
        if self.curvature != Curvature::Least && kept.len() < with_goals {
            // Versions before 1.7.0 did not save them.
            let mut more = try_vec(f64::NAN, with_goals)?;
            more[..kept.len()].copy_from_slice(kept);
            *kept = more;
        }
        let (designs, others) = kept.split_at_mut(2 * len);
        let (before, earlier) = designs.split_at_mut(len);
        let (low, others) = others.split_at_mut(len);
        let (high, goals_before) = others.split_at_mut(len);
        self.move_asymptotes(pool, design, starts, [before, earlier], [&mut *low, &mut *high]);

        // The approximation compares the derivatives with plain numbers. With a mean derivative of 1 for the goal, or for the one with
        // the largest, and the same factor for the limits as the cells become more, neither units nor mesh matter.
        let total = |goal: &Goal| sum(pool, len, |piece| goal.change[piece].iter().map(|g| g.abs()).sum());
        let total = largest(goals.iter().map(total));
        let count = len as f64;
        let scale = if total > 0.0 && total < f64::INFINITY {
            count / total
        } else {
            1.0
        };
        let larger = |a: f64, b: f64| if a > b { a } else { b };
        let smaller = |a: f64, b: f64| if a < b { a } else { b };
        let place = |cell: usize| {
            let (x, low, high) = (design[cell], low[cell], high[cell]);
            let (least, most) = bounds(self.zones[cell]);
            let step = self.move_limit * (most - least);
            Place {
                x,
                low,
                high,
                from: larger(least, larger(low + KEPT * (x - low), x - step)),
                to: smaller(most, smaller(high - KEPT * (high - x), x + step)),
            }
        };
        // The factors of the goal `n`
        let approximated = |n: usize, cell: usize| {
            let (x, low, high) = (design[cell], low[cell], high[cell]);
            let (least, most) = bounds(self.zones[cell]);
            let goal = scale * goals[n].change[cell];
            let moved = (x - before[cell]).abs() > MOVED * (high - low);
            let fitted = if fits && moved {
                through(
                    [low, x, high],
                    goal,
                    before[cell],
                    scale / count * goals_before[n * len + cell],
                )
            } else {
                None
            };
            let rests = fits && !moved && x > least && x < most;
            let curved = if rests { CURVED_AT_REST } else { CURVED };
            let convex = curved * goal.abs() + CONVEX / (high - low);
            fitted.unwrap_or([larger(goal, 0.0) + convex, larger(-goal, 0.0) + convex])
        };
        let limited = |n: usize, cell: usize| {
            let change = count * self.limited[n][cell];
            [larger(change, 0.0), larger(-change, 0.0)]
        };
        let balance = |own: &(dyn Fn(usize, usize) -> [f64; 2] + Sync)| {
            let balance = Balance {
                goals: &goals.iter().map(|goal| scale * goal.value / count).collect::<Vec<_>>(),
                excess: self.excess,
                place: &place,
                factors: &|cell, factors| {
                    let (of_goals, of_limits) = factors.split_at_mut(goals.len());
                    of_goals.iter_mut().enumerate().for_each(|(n, to)| *to = own(n, cell));
                    of_limits
                        .iter_mut()
                        .enumerate()
                        .for_each(|(n, to)| *to = limited(n, cell));
                },
            };
            balance.multipliers(pool, len)
        };
        // Of several goals: first p of each, then p and q of all, each goal by what it counts
        let mut together = vec![];
        if goals.len() > 1 {
            together = try_vec(0.0, goals.len() * len)?;
            for (n, p) in together.chunks_exact_mut(len).enumerate() {
                change(pool, [p], |piece, [p]| {
                    piece.zip(p).for_each(|(cell, p)| *p = approximated(n, cell)[0]);
                });
            }
            // The approximation has the derivative of the goal.
            let (shares, _) = balance(&|n, cell| {
                let p = together[n * len + cell];
                [p, p - scale * goals[n].change[cell]]
            });
            let (p, others) = together.split_at_mut(len);
            let (q, others) = others.split_at_mut(len);
            change(pool, [p, q], |piece, [p, q]| {
                for ((cell, p), q) in piece.zip(p).zip(q) {
                    let mut all = shares[0] * *p + shares[1] * *q;
                    for (share, other) in shares[2..].iter().zip(others.chunks_exact(len)) {
                        all += share * other[cell];
                    }
                    let change = goals.iter().zip(&shares).map(|(goal, share)| share * goal.change[cell]);
                    (*p, *q) = (all, all - scale * change.sum::<f64>());
                }
            });
        }
        let goal = |cell: usize| {
            if together.is_empty() {
                approximated(0, cell)
            } else {
                [together[cell], together[len + cell]]
            }
        };
        let multipliers = if let [first, second] = *self.excess {
            let term = |cell: usize| {
                let [[p, q], [first, more], [second, less]] = [goal(cell), limited(0, cell), limited(1, cell)];
                Term {
                    at: place(cell),
                    p: [p, first, second],
                    q: [q, more, less],
                }
            };
            let found = search([first, second].map(|e| count * e), |multipliers| {
                sums(pool, len, |piece| {
                    piece.fold([0.0; 5], |mut all, cell| {
                        let added = term(cell).added(multipliers);
                        all.iter_mut().zip(added).for_each(|(all, x)| *all += x);
                        all
                    })
                })
            });
            found.to_vec()
        } else {
            balance(&|_, cell| goal(cell)).1
        };
        // The oldest design makes room for the new one.
        change(pool, [&mut *earlier], |piece, [new]| {
            for (cell, new) in piece.zip(new) {
                let [mut p, mut q] = goal(cell);
                for (n, multiplier) in multipliers.iter().enumerate() {
                    let [more, less] = limited(n, cell);
                    p += multiplier * more;
                    q += multiplier * less;
                }
                *new = place(cell).best(p, q);
            }
        });
        if !goals_before.is_empty() {
            for (goal, before) in goals.iter().zip(goals_before.chunks_exact_mut(len)) {
                change(pool, [before], |piece, [kept]| {
                    for (kept, now) in kept.iter_mut().zip(&goal.change[piece]) {
                        *kept = count * now;
                    }
                });
            }
        }
        Ok(largest(change(
            pool,
            [design, before, earlier],
            |_, [x, before, earlier]| {
                let mut most = 0.0;
                for ((x, before), earlier) in x.iter_mut().zip(before).zip(earlier) {
                    let new = *earlier;
                    (*earlier, *before, *x) = (*before, *x, new);
                    let step = (new - *before).abs();
                    most = if step > most || step.is_nan() { step } else { most };
                }
                most
            },
        )))
    }

    fn move_asymptotes(
        &self,
        pool: &Pool,
        design: &[f64],
        starts: bool,
        [before, earlier]: [&[f64]; 2],
        both: [&mut [f64]; 2],
    ) {
        let farthest = if self.goals.len() > 1 {
            FARTHEST_OF_SEVERAL
        } else {
            FARTHEST
        };
        change(pool, both, |piece, [low, high]| {
            for ((cell, low), high) in piece.zip(low).zip(high) {
                let (least, most) = bounds(self.zones[cell]);
                let (x, range) = (design[cell], most - least);
                let away = |distance: f64| distance.clamp(NEAREST * range, farthest * range);
                let (below, above) = if starts {
                    (START * range, START * range)
                } else {
                    let turned = (x - before[cell]) * (before[cell] - earlier[cell]);
                    let factor = match turned {
                        t if t > 0.0 => AWAY,
                        t if t < 0.0 => CLOSER,
                        _ => 1.0,
                    };
                    let distance = |d: f64| away(factor * d);
                    (distance(before[cell] - *low), distance(*high - before[cell]))
                };
                (*low, *high) = (x - below, x + above);
            }
        });
    }
}

/// The factors of a [`Term`] for the goal that give its derivative at `x` and the one it had at `before`. `None` if the
/// approximation had no minimum, or if nothing is known about `before`.
fn through([low, x, high]: [f64; 3], goal: f64, before: f64, goal_before: f64) -> Option<[f64; 2]> {
    if before <= low || before >= high {
        return None;
    }
    let square = |a: f64| a * a;
    let (up, down) = (square((high - x) / (high - before)), square((x - low) / (before - low)));
    let p = (goal_before - goal * down) / (up - down);
    (p > 0.0 && p > goal && p < f64::INFINITY).then_some([p, p - goal])
}

/// The multipliers at which both limits are met, or 0 where a limit does not matter, or [`DEAREST`] where it cannot be
/// met. `added` gives the sums of [`Term::added`]. The more a multiplier, the less of its quantity there is, also when
/// the first multiplier follows the second. So one search in the other finds them.
fn search(excess: [f64; 2], added: impl Fn([f64; 2]) -> [f64; 5]) -> [f64; 2] {
    let mut first = 1.0;
    let second = root(1.0, |second| {
        let mut at = [0.0; 5];
        first = root(first, |first| {
            at = added([first, second]);
            (excess[0] + at[0], at[2])
        });
        let [_, more, by_first, by_both, by_second] = at;
        let follows = first > 0.0 && first < DEAREST && by_first < 0.0;
        let slope = by_second - if follows { by_both * by_both / by_first } else { 0.0 };
        (excess[1] + more, slope)
    });
    [first, second]
}

/// Where a falling function gets 0, between 0 and [`DEAREST`], or the end where it comes closest. `at` gives value and
/// slope and is called last for the place that is returned.
fn root(start: f64, mut at: impl FnMut(f64) -> (f64, f64)) -> f64 {
    // Beyond the ends until these have been tried.
    let (mut low, mut high) = (-1.0, 2.0 * DEAREST);
    let mut x = start;
    let mut last = f64::INFINITY;
    // Each step either is Newton's and at most half as long as the one before, or shrinks the interval.
    for _ in 0..MOST_STEPS {
        let (value, slope) = at(x);
        if value > 0.0 {
            low = x;
        } else {
            high = x;
        }
        if value == 0.0 || low == DEAREST || high == 0.0 || value.is_nan() {
            break;
        }
        // Where nothing gives way, the slope is 0 and this ends at 0 or DEAREST.
        let newton = (x + value / slope.abs()).clamp(0.0, DEAREST);
        // The value is a sum over all cells, whose rounding keeps the steps from becoming much shorter.
        if (newton - x).abs() <= ROUNDING * x {
            break;
        }
        let next = if newton > low && newton < high && (newton - x).abs() <= 0.5 * last {
            newton
        } else {
            0.5 * (low.max(0.0) + high.min(DEAREST))
        };
        last = (next - x).abs();
        if last <= PRECISION * x || high - low <= PRECISION * high {
            break;
        }
        x = next;
    }
    x
}
const MOST_STEPS: usize = 200;
const PRECISION: f64 = 1e-12;
const ROUNDING: f64 = 1e-10;

#[cfg(test)]
mod tests {
    use super::super::update::only;
    use super::*;

    /// The best design for Σ weight / x with limits of Σ x and Σ cost · x follows from their multipliers 1 and 2.
    const WEIGHTS: [f64; 5] = [0.2, 0.3, 0.45, 0.6, 0.9];
    const COSTS: [f64; 5] = [1.0, 0.2, 0.7, 0.1, 0.5];

    fn best() -> [f64; 5] {
        std::array::from_fn(|i| (WEIGHTS[i] / (1.0 + 2.0 * COSTS[i])).sqrt())
    }

    fn optimized(scale: f64, curvature: Curvature) -> Vec<f64> {
        let total = |x: &[f64], cost: &[f64]| x.iter().zip(cost).map(|(x, c)| x * c).sum::<f64>();
        let most = [total(&best(), &[1.0; 5]), total(&best(), &COSTS)];
        let (mut design, mut kept) = (vec![0.5; 5], vec![]);
        for iteration in 1..=60 {
            let goal: Vec<f64> = design.iter().zip(WEIGHTS).map(|(x, w)| -scale * w / (x * x)).collect();
            Update {
                goals: &only(&goal),
                limited: &[&[1.0 / most[0]; 5], &COSTS.map(|c| c / most[1])],
                excess: &[
                    total(&design, &[1.0; 5]) / most[0] - 1.0,
                    total(&design, &COSTS) / most[1] - 1.0,
                ],
                zones: &[Zone::Free; 5],
                move_limit: 0.1,
                iteration,
                curvature,
            }
            .apply(&Pool::new(), &mut design, &mut kept)
            .unwrap();
        }
        design
    }

    #[test]
    fn updates_run_to_the_best_design_whatever_the_size_of_the_goal() {
        for curvature in [Curvature::Least, Curvature::Fitted { anew: false }] {
            for scale in [1e-12, 1.0, 1e12] {
                for (x, best) in optimized(scale, curvature).iter().zip(best()) {
                    assert!((x - best).abs() < 1e-6, "{scale}: {x} {best}");
                }
            }
        }
    }

    #[test]
    fn a_fitted_approximation_has_the_derivatives_of_two_designs() {
        let [low, x, high] = [0.1, 0.5, 1.3];
        for (goal, before, goal_before) in [(-2.0, 0.4, -4.0), (1.0, 0.7, 2.5), (-1.0, 0.6, 0.5)] {
            let [p, q] = through([low, x, high], goal, before, goal_before).unwrap();
            let derivative = |at: f64| {
                let (up, down) = ((high - x) / (high - at), (x - low) / (at - low));
                p * up * up - q * down * down
            };
            assert!((derivative(x) - goal).abs() < 1e-12 && (derivative(before) - goal_before).abs() < 1e-12);
        }
        // No minimum, an asymptote in between, and nothing known.
        for (before, goal_before) in [(0.4, -1.0), (0.05, -200.0), (0.4, f64::NAN)] {
            assert_eq!(through([low, x, high], -2.0, before, goal_before), None);
        }
    }

    /// The goal is a parabola each, so nothing but the curvature says how far its best density is.
    #[test]
    fn a_fitted_approximation_gets_close_in_fewer_updates_and_stays_there() {
        let best = [0.31, 0.42, 0.58, 0.66, 0.73];
        let far = |curvature| {
            let (mut design, mut kept) = (vec![0.5; 5], vec![]);
            (1..=60)
                .map(|iteration| {
                    let goal: Vec<f64> = design.iter().zip(best).map(|(x, best)| x - best).collect();
                    Update {
                        goals: &only(&goal),
                        limited: &[&[1.0; 5], &[0.0; 5]],
                        excess: &[-1.0, -1.0],
                        zones: &[Zone::Free; 5],
                        move_limit: 0.1,
                        iteration,
                        curvature,
                    }
                    .apply(&Pool::new(), &mut design, &mut kept)
                    .unwrap();
                    design
                        .iter()
                        .zip(best)
                        .map(|(x, best)| (x - best).abs())
                        .fold(0.0, f64::max)
                })
                .skip(12)
                .fold(0.0, f64::max)
        };
        let [least, fitted] = [Curvature::Least, Curvature::Fitted { anew: false }].map(far);
        assert!(fitted < 1e-5 && least > 1e-2, "{fitted:e} {least:e}");
    }

    #[test]
    fn rounding_is_no_curvature() {
        // The first density has hardly moved, and its derivative differs in the last digits. Together they say that its goal is
        // flat below it.
        let (x, goal) = (0.5, 1e-3);
        let (before, goal_before) = (x - 1e-12, goal * (1.0 - 4.1e-12));
        let [p, q] = through([0.0, x, 1.0], goal, before, goal_before).unwrap();
        assert!(q < 0.1 * p, "{p} {q}");
        let mut design = [x, 0.9];
        Update {
            goals: &only(&[goal, -1.0]),
            limited: &[&[0.5; 2], &[0.0; 2]],
            excess: &[-1.0, -1.0],
            zones: &[Zone::Free; 2],
            move_limit: 0.1,
            iteration: 9,
            curvature: Curvature::Fitted { anew: false },
        }
        .apply(
            &Pool::new(),
            &mut design,
            &mut vec![before, 0.8, before, 0.7, 0.0, 0.3, 1.0, 1.3, 2.0 * goal_before, -2.0],
        )
        .unwrap();
        assert!((design[0] - x).abs() < 1e-5 && design[1] > 0.95, "{design:?}");
    }

    fn update(start: f64, zone: Zone, excess: [f64; 2]) -> f64 {
        let mut design = vec![start; 3];
        let change = Update {
            goals: &only(&[-1.0; 3]),
            limited: &[&[0.4; 3], &[0.4; 3]],
            excess: &excess,
            zones: &[zone; 3],
            move_limit: 0.1,
            iteration: 1,
            curvature: Curvature::Least,
        }
        .apply(&Pool::new(), &mut design, &mut vec![])
        .unwrap();
        assert!(change <= 0.1 && design.iter().all(|x| *x == design[0]), "{design:?}");
        design[0]
    }

    #[test]
    fn rounding_does_not_prolong_the_search() {
        let mut calls = 0;
        // A sum over many cells, which gets 0 nowhere
        let found = root(1.3, |x| {
            calls += 1;
            let value = 2.0 / (x * x) - 1.0;
            (value + 2e-11 * if value > 0.0 { 1.0 } else { -1.0 }, -4.0 / (x * x * x))
        });
        assert!((found - 2f64.sqrt()).abs() < 1e-9);
        assert!(calls < 10, "{calls}");
    }

    #[test]
    fn limits_and_zones_hold() {
        let close = |x: f64, to: f64| assert!((x - to).abs() < 1e-12, "{x} instead of {to}");
        // No limit matters, or one or both cannot be met.
        close(update(0.5, Zone::Free, [-1.0, -1.0]), 0.6);
        close(update(0.5, Zone::Free, [1.0, -1.0]), 0.4);
        close(update(0.5, Zone::Free, [-1.0, 1.0]), 0.4);
        close(update(0.5, Zone::Free, [1.0, 1.0]), 0.4);
        // Zones have a smaller range, and the move limit is a share of it.
        close(update(0.995, Zone::Solid, [1.0, 1.0]), 0.994);
        close(update(0.005, Zone::Void, [-1.0, -1.0]), 0.006);
        close(update(0.99, Zone::Solid, [1.0, 1.0]), 0.99);
        close(update(0.0, Zone::Void, [1.0, 1.0]), 0.0);
    }
}
