//! How far the surface has to move for the strictest limit to just hold. Each round moves it from the result that the optimization has made,
//! not from the round before, so nothing adds up.

use super::field::{Shape, Shifting};
use crate::Surface;
use crate::place::{FaceCondition, Held};
use crate::recalculate::Recalculated;
use crate::scan::bad;
use crate::struts::faces;
use crate::vector::Vec3;
use topo_core::job::{Context, JobError};
use topo_core::math::{ln, pow};

/// What of each limit may be used: the values of two meshes differ by about the rest, and a frequency is this much too high on one.
const OF_STRESS: f64 = 0.97;
const OF_DISPLACEMENT: f64 = 0.99;
const OF_FREQUENCY: f64 = 0.995;
/// So close to that it is enough. On an axis that turns shares into steps of the same size: 1 %
const CLOSE: f64 = 0.01;
/// More than what values jump by between two shifts, such as where a thin strut breaks
const RESERVE: f64 = 0.05;
const MOST_ROUNDS: usize = 10;
/// The farthest that the surface moves, in cells of the optimization: more of a change is the task of another run.
const REACH: f64 = 1.5;
/// More cells of the recalculation than this take minutes for each round and hardly change the values.
const MOST_CELLS: f64 = 1e5;
/// With fewer cells than this thin places are too stiff, and often no mesh follows them.
const FEWEST_CELLS: f64 = 2e4;
/// Close enough to a shift that leaves no part to calculate, in cells of the optimization: finding that out takes the longest.
const CLOSE_TO_NONE: f64 = 0.1;
/// So much farther, in cells of the optimization, if no mesh fits the result as it is.
const ASIDE: f64 = 0.02;
const MOST_ASIDE: usize = 3;
/// So often a shift beyond one that no mesh fits is tried: finding out that none fits takes longer than a round.
const MOST_GAPS: usize = 2;

/// At least one of the last three
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    /// The least thickness that moving inwards may leave, 0 for none
    pub thickness: f64,
    /// Von Mises, not right beside supports and loads
    pub stress: Option<f64>,
    /// Of the place that moves farthest, under any of the loads
    pub displacement: Option<f64>,
    /// The least natural one
    pub frequency: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    Stress,
    Displacement,
    Frequency,
}

/// What a round has found
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tried {
    /// Outwards, below 0 inwards
    pub shift: f64,
    pub volume: f64,
    pub stress: f64,
    pub displacement: f64,
    pub frequency: Option<f64>,
    /// The limit that is used most, and how much of it
    pub strictest: Limit,
    pub used: f64,
}

impl Tried {
    pub fn holds(&self) -> bool {
        self.used <= 1.0
    }
}

pub struct Learned {
    /// Of those so far
    pub is_best: bool,
    pub is_enough: bool,
}

/// Refuses what the recalculation has no values for that a limit could be compared with.
pub fn check(conditions: &[FaceCondition]) -> Result<(), JobError> {
    for (n, condition) in conditions.iter().enumerate() {
        let what = match faces(condition).0 {
            FaceCondition::Output { .. } => "the surface of a mechanism cannot be adjusted",
            FaceCondition::Force { aim: Some(_), .. } => {
                "the surface cannot be adjusted to a force of uncertain direction yet"
            }
            _ => continue,
        };
        return bad(format!("condition {}: {what}", n + 1));
    }
    Ok(())
}

/// A shift and the logarithm of what is used of the share allowed of a limit, above 0 if that is too much
type At = (f64, f64);

pub struct Adjustment {
    shifting: Shifting,
    limits: Limits,
    /// Right beside them the stress depends on the mesh.
    held: Held,
    beside: f64,
    /// Of the part that moves
    area: f64,
    cell: f64,
    /// Of the recalculation
    size: f64,
    /// The closest on both sides of the goal: the one that is too thin and the one that holds
    thin: Option<At>,
    thick: Option<At>,
    /// A shift that no mesh fits, and what was too thin before: often a mesh fits again farther on.
    gap: Option<(f64, Option<At>)>,
    gaps: usize,
    next: f64,
    tried: Vec<Tried>,
    best: Option<usize>,
    rounds: usize,
    aside: usize,
}

impl Limits {
    /// Refuses what nothing can be found for, before a run that may take hours.
    pub fn check(&self) -> Result<(), JobError> {
        let limits = [self.stress, self.displacement, self.frequency];
        let mut given = limits.iter().flatten().peekable();
        if given.peek().is_none() {
            return bad("the surface needs a limit to move to: a stress, a displacement or a frequency");
        }
        if !given.all(|x| x.is_finite() && *x > 0.0) || !(self.thickness.is_finite() && self.thickness >= 0.0) {
            return bad("the limits have to be above zero, and the least thickness not below it");
        }
        Ok(())
    }
}

impl Adjustment {
    /// `volume`: of the result. Right beside supports and loads, at most `beside` away, the stress does not count.
    pub fn new(
        shape: &Shape<'_>,
        limits: Limits,
        volume: f64,
        beside: f64,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        limits.check()?;
        check(shape.conditions)?;
        let cell = shape.cell;
        let across = |volume: f64| pow(volume, 1.0 / 3.0);
        let shifting = Shifting::new(shape, limits.thickness, REACH * cell, cx)?;
        Ok(Self {
            held: Held::new(shape.part, shape.conditions, cx)?,
            beside,
            area: shifting.area(),
            shifting,
            limits,
            cell,
            size: cell.clamp(across(volume / MOST_CELLS), across(volume / FEWEST_CELLS)),
            thin: None,
            thick: None,
            gap: None,
            gaps: 0,
            next: 0.0,
            tried: vec![],
            best: None,
            rounds: 0,
            aside: 0,
        })
    }

    /// Of the cells to calculate the part with
    pub fn size(&self) -> f64 {
        self.size
    }

    /// Edge of the cells that the surface is made on
    pub fn fineness(&self) -> f64 {
        self.shifting.size()
    }

    /// The shift of this round
    pub fn shift(&self) -> f64 {
        self.next
    }

    /// The surface of this round, which goes on beyond the sides of the part; `None` for that of the result as it is
    pub fn surface(&self, cx: &Context<'_>) -> Result<Option<Surface>, JobError> {
        let moved = (self.next != 0.0).then(|| self.shifting.surface(self.next, cx));
        moved.transpose()
    }

    /// For points of the best part: from where they have come, to where they are
    pub fn ways(&self, points: &[Vec3], cx: &Context<'_>) -> Result<Vec<Vec3>, JobError> {
        self.shifting
            .ways(points, self.best().map_or(0.0, |best| best.shift), cx)
    }

    /// Whether a shift that holds is known, so that one without a mesh may be given up early
    pub fn can_go_back(&self) -> bool {
        self.thick.is_some()
    }

    /// The first one is the result as it is.
    pub fn tried(&self) -> &[Tried] {
        &self.tried
    }

    /// The lightest that holds, or the one that lacks least
    pub fn best(&self) -> Option<&Tried> {
        self.best.map(|n| &self.tried[n])
    }

    /// Whether the limits allow clearly more than the best part uses, because nothing thinner that holds could be calculated
    pub fn has_reserve(&self) -> bool {
        let thin = self.gap.map_or(self.thin, |gap| gap.1);
        let least = match thin {
            Some((_, over)) if over.is_finite() => RESERVE,
            _ => CLOSE,
        };
        self.best()
            .is_some_and(|best| best.holds() && self.goal(best.used, best.strictest) < -least)
    }

    fn goal(&self, used: f64, limit: Limit) -> f64 {
        let share = match limit {
            Limit::Stress => OF_STRESS,
            Limit::Displacement => OF_DISPLACEMENT,
            Limit::Frequency => OF_FREQUENCY,
        };
        ln(used / share)
    }

    /// With the values of this round. Afterwards there is another shift, unless it is enough.
    pub fn learn(&mut self, volume: f64, values: &Recalculated, cx: &Context<'_>) -> Result<Learned, JobError> {
        let near = self.held.near(&values.surface.points, self.beside, cx)?;
        let far = values.stress.iter().zip(near).filter(|(_, near)| !near);
        let stress = far.fold(0.0f64, |most, (stress, _)| most.max(*stress));
        let used = [
            (Limit::Stress, self.limits.stress.map(|most| stress / most)),
            (
                Limit::Displacement,
                self.limits.displacement.map(|most| values.farthest / most),
            ),
            (
                Limit::Frequency,
                self.limits
                    .frequency
                    .zip(values.frequency)
                    .map(|(least, own)| least / own),
            ),
        ];
        let used = used.into_iter().filter_map(|(limit, used)| Some((limit, used?)));
        let Some((strictest, used)) = used.max_by(|a, b| self.goal(a.1, a.0).total_cmp(&self.goal(b.1, b.0))) else {
            return bad("a value that is limited is missing");
        };
        let now = Tried {
            shift: self.next,
            volume,
            stress,
            displacement: values.farthest,
            frequency: values.frequency,
            strictest,
            used,
        };
        let over = self.goal(used, strictest).max(-1e3); // a part without a load uses nothing
        let is_better = self.best().is_none_or(|best| match (now.holds(), best.holds()) {
            (true, true) => now.volume < best.volume,
            (false, false) => now.used < best.used,
            (holds, _) => holds,
        });
        if is_better {
            self.best = Some(self.tried.len());
        }
        self.tried.push(now);
        self.rounds += 1;
        self.aside = 0;
        let is_enough = (-CLOSE..=0.0).contains(&over) || !self.find_next((self.next, over), volume);
        Ok(Learned {
            is_best: is_better,
            is_enough: is_enough || self.rounds >= MOST_ROUNDS,
        })
    }

    /// In the place of `learn` if the part came apart: whether another shift is worth its time
    pub fn learn_apart(&mut self) -> bool {
        self.rounds += 1;
        // Without one that holds the result itself does not hang together.
        self.thick.is_some() && self.rounds < MOST_ROUNDS && self.find_next((self.next, f64::INFINITY), 0.0)
    }

    /// In the place of `learn` if no mesh fits: whether another shift is worth its time. Either the part has become too thin or it is
    /// chance, so the search goes back and then tries to get past this shift. Without one that holds it goes halfway back to the one that
    /// is too thin, and if nothing is known yet, right beside.
    pub fn vary(&mut self) -> bool {
        if self.thick.is_some() {
            self.gap.get_or_insert((self.next, self.thin));
            return self.learn_apart();
        }
        self.aside += 1;
        self.rounds += 1;
        if let Some(thin) = self.thin {
            self.next = 0.5 * (thin.0 + self.next);
            return self.aside <= MOST_ASIDE && self.rounds < MOST_ROUNDS;
        }
        let step = ASIDE * self.cell * if self.aside.is_multiple_of(2) { -1.0 } else { 1.0 };
        self.next += self.aside as f64 * step;
        self.next.abs() <= REACH * self.cell && self.aside <= MOST_ASIDE
    }

    /// False if there is none that could be better
    fn find_next(&mut self, now: At, volume: f64) -> bool {
        let reach = REACH * self.cell;
        let goes_past = now.1.is_finite() && (now.1 > 0.0 || self.gaps < MOST_GAPS);
        let past = if goes_past { self.gap.take() } else { None };
        if let Some((_, thin)) = past.filter(|_| now.1 <= 0.0) {
            self.thin = thin;
            self.gaps += 1;
        }
        let (before_thin, before_thick) = (self.thin, self.thick);
        // Values scatter, so what was learned last may contradict the rest: it counts.
        if now.1 > 0.0 {
            self.thin = Some(now);
            self.thick = self.thick.filter(|thick| thick.0 > now.0);
        } else {
            self.thick = Some(now);
            self.thin = self.thin.filter(|thin| thin.0 < now.0);
        }
        let slope_to = |other: Option<At>| {
            other
                .filter(|other| other.1.is_finite())
                .map(|other| (now.1 - other.1) / (now.0 - other.0))
                .filter(|slope| *slope < 0.0)
        };
        // Of the one before on the same side
        let other = if now.1 > 0.0 { before_thin } else { before_thick };
        let goal = -0.5 * CLOSE;
        self.next = match (self.thin, self.thick) {
            (Some(thin), Some(thick)) => {
                let wide = thick.0 - thin.0;
                let close = if thin.1.is_finite() { 0.5 * CLOSE } else { CLOSE_TO_NONE };
                if wide < close * self.cell {
                    return false;
                }
                let share = if thin.1.is_infinite() {
                    0.5
                } else if let Some(slope) = slope_to(other) {
                    // The other side may be far away, and a line to it would make the search creep.
                    (now.0 + (goal - now.1) / slope - thin.0) / wide
                } else {
                    (thin.1 - goal) / (thin.1 - thick.1)
                };
                // Not right beside one of them again
                thin.0 + wide * share.clamp(0.05, 0.95)
            }
            // Only one side is known.
            _ => {
                // A moved surface changes the volume by its area, and stiffness by about the same share.
                let step = (goal - now.1) / slope_to(other).unwrap_or(-self.area / volume);
                let last = other.map_or(0.5 * reach, |other| 3.0 * (now.0 - other.0).abs());
                (now.0 + step.clamp(-last, last)).clamp(-reach, reach)
            }
        };
        // Not right beside the shift without a mesh again, but on a side of it that is still open, the thicker one first
        if let Some((gap, _)) = past {
            let beside = CLOSE_TO_NONE * self.cell;
            let is_open = |shift: f64| {
                shift >= -reach
                    && self.thin.is_none_or(|thin| thin.0 < shift)
                    && self.thick.is_none_or(|thick| shift < thick.0)
            };
            if (self.next - gap).abs() < beside {
                let Some(shift) = [gap + beside, gap - beside].into_iter().find(|shift| is_open(*shift)) else {
                    return false;
                };
                self.next = shift;
            }
        }
        self.next != now.0
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{block, with};
    use super::*;

    #[test]
    fn goes_back_halfway_from_a_shift_that_no_mesh_fits() {
        with(1, |cx| {
            let part = block([0.0; 3], [20.0; 3]);
            let result = block([5.0, 5.0, 0.0], [15.0, 15.0, 20.0]);
            let shape = Shape {
                surface: &result,
                part: &part,
                conditions: &[],
                together: &[],
                pockets: &[],
                cell: 1.0,
            };
            let limits = Limits {
                displacement: Some(1.0),
                ..Limits::default()
            };
            let mut search = Adjustment::new(&shape, limits, 2000.0, 0.0, cx).unwrap();
            let best = Tried {
                shift: 0.0,
                volume: 2000.0,
                stress: 0.0,
                displacement: 0.5,
                frequency: None,
                strictest: Limit::Displacement,
                used: 0.5,
            };
            search.tried.push(best);
            search.best = Some(0);
            search.thick = Some((0.0, ln(0.5 / OF_DISPLACEMENT)));
            search.next = -0.8;
            let mut shifts = vec![];
            while search.vary() {
                shifts.push(search.shift());
            }
            assert_eq!(shifts, [-0.4, -0.2, -0.1, -0.05]);
            assert!(search.has_reserve(), "the limit allows more than there is a part for");

            // One that holds, and the search goes on past the shift without a mesh.
            search.gap = Some((-0.8, Some((-1.5, 0.3))));
            search.thin = Some((-0.8, f64::INFINITY));
            search.thick = Some((0.0, -0.7));
            search.next = -0.4;
            assert!(search.find_next((-0.4, -0.5), 1800.0));
            assert!(search.shift() < -0.85 && search.shift() > -1.5, "{}", search.shift());
            assert!(search.has_reserve(), "half of the limit");
            search.tried[0].used = 0.96;
            assert!(!search.has_reserve(), "a shift that is too thin is known");
            search.thin = None;
            assert!(search.has_reserve(), "nothing thinner was calculated");
            search.tried[0].used = 0.5;

            // No room between the two: beyond it
            search.gap = Some((-0.5, Some((-1.5, 0.3))));
            search.thin = Some((-0.5, f64::INFINITY));
            search.thick = Some((0.0, -0.7));
            search.next = -0.45;
            assert!(search.find_next((-0.45, -0.02), 1800.0));
            assert!((search.shift() + 0.6).abs() < 1e-9, "{}", search.shift());

            search.thick = None;
            search.thin = Some((0.0, 0.1));
            search.next = 0.5;
            assert!(search.vary());
            assert_eq!(search.shift(), 0.25, "back to the one that is too thin");

            search.thin = None;
            search.next = 0.0;
            assert!(search.vary());
            assert!(
                search.shift() != 0.0 && search.shift().abs() < 0.1,
                "right beside the result"
            );
        });
    }

    #[test]
    fn a_limit_is_met_in_a_few_rounds_also_from_far_away() {
        with(2, |cx| {
            let part = block([0.0; 3], [20.0; 3]);
            let result = block([5.0, 5.0, 0.0], [15.0, 15.0, 20.0]);
            let shape = Shape {
                surface: &result,
                part: &part,
                conditions: &[],
                together: &[],
                pockets: &[],
                cell: 2.5,
            };
            let limits = Limits {
                displacement: Some(1.0),
                ..Limits::default()
            };
            // What a bending wall uses of its limit, thinner than the volume tells and thicker
            for (thick, used) in [
                (2.0f64, 1.2f64),
                (2.0, 3.0),
                (6.0, 1.2),
                (6.0, 0.8),
                (10.0, 0.5),
                (10.0, 0.9),
            ] {
                let mut search = Adjustment::new(&shape, limits, 2000.0, 0.0, cx).unwrap();
                let over = |shift: f64| ln(used * pow(thick / (thick + 2.0 * shift), 3.0));
                let mut rounds = 1;
                while !(-CLOSE..=0.0).contains(&over(search.shift())) {
                    assert!(search.find_next((search.shift(), over(search.shift())), 2000.0));
                    rounds += 1;
                }
                assert!(rounds <= 6, "{rounds} for {thick} and {used}");
            }
        });
    }
}
