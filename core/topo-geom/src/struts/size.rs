//! The lightest joints and diameters for given struts: linear programs one after another, each within the region where the
//! last one could be trusted.

use super::dense::dot;
use super::frame::{Case, Frame, Layout, Limits, Values};
use super::linear::minimize;
use super::tangled::price;
use crate::vector::{Vec3, length, sub};
use std::cmp::Ordering;
use topo_core::job::Context;

/// What broken limits cost, in volumes of [`Settings::volume`] for each whole limit
const PRICE: f64 = 1.0;
/// A design that breaks no limit by more than this keeps them.
pub const KEPT: f64 = 2e-3;

pub struct Settings {
    /// Of every strut
    pub least: f64,
    pub most: f64,
    /// Allowed stress
    pub stress: f64,
    pub buckling: f64,
    /// About that of a good design, so that the merits of all designs can be compared
    pub volume: f64,
    /// About a third of the length of a strut: what counts as far for joints
    pub far: f64,
    /// About the diameter of a strut
    pub thick: f64,
}

/// How long to search
#[derive(Clone, Copy)]
pub struct Effort {
    pub iterations: usize,
    pub rounds: usize,
    /// How far a joint may move, in [`Settings::far`]
    pub reach: f64,
    /// First step
    pub step: f64,
    /// Ends early if it does not look as if this merit will be reached.
    pub hopeless: f64,
}

#[derive(Clone)]
pub struct Sized {
    pub layout: Layout,
    /// Allowed stress of each bar, relative to [`Settings::stress`]
    pub shares: Vec<f64>,
    /// Volume and price of what is broken or too close to each other, in [`Settings::volume`]
    pub merit: f64,
    /// By how much the worst limit is broken
    pub broken: f64,
    pub volume: f64,
    pub buckling: Vec<f64>,
}

impl Sized {
    /// The better one first
    pub fn order(&self, other: &Self) -> Ordering {
        let breaks = |one: &Self| one.broken >= KEPT;
        breaks(self)
            .cmp(&breaks(other))
            .then(self.merit.total_cmp(&other.merit))
    }

    /// Limits that are kept come before merit, which has to differ by more than `least`.
    pub fn is_better_than(&self, other: &Self, least: f64) -> bool {
        match (self.broken < KEPT, other.broken < KEPT) {
            (true, false) => true,
            (false, true) => false,
            _ => self.merit < other.merit - least,
        }
    }
}

impl Settings {
    /// About what the struts here need
    pub fn new(layout: &Layout, least: f64, stress: f64, buckling: f64) -> Self {
        let count = layout.bars.len().max(1) as f64;
        let long = layout
            .bars
            .iter()
            .map(|[a, b]| length(sub(layout.joints[*a], layout.joints[*b])))
            .sum::<f64>()
            / count;
        let thick = (layout.diameters.iter().sum::<f64>() / count).max(least);
        Self {
            least,
            most: (4.0 * thick).max(4.0 * least),
            stress,
            buckling,
            volume: 1.0,
            far: 0.4 * long,
            thick,
        }
    }

    /// Makes all struts thicker or thinner at once until they about keep the limits, and takes their volume for that of a good design.
    pub fn fit(&mut self, case: &Case, layout: &mut Layout) -> bool {
        let frame = Frame::new(case, layout);
        let stress = vec![self.stress; layout.bars.len()];
        for _ in 0..12 {
            let limits = Limits {
                stress: &stress,
                buckling: self.buckling,
                unit: self.thick,
            };
            let Some((values, _)) = frame.evaluate(&layout.joints, &layout.diameters, &limits, false) else {
                return false;
            };
            self.volume = values.volume;
            let worst = values.buckling.iter().fold(f64::INFINITY, |a, b| a.min(*b));
            // Roots that only have to be about right: between the second and the third power, and the fourth
            let need = (values.stress / self.stress)
                .max((self.buckling / worst).sqrt())
                .sqrt()
                .clamp(0.5, 2.0);
            layout
                .diameters
                .iter_mut()
                .for_each(|d| *d = (*d * need).max(self.least));
            if (need - 1.0).abs() < 0.03 {
                break;
            }
        }
        let thickest = layout.diameters.iter().fold(self.least, |a, b| a.max(*b));
        self.thick = layout.diameters.iter().sum::<f64>() / layout.bars.len() as f64;
        self.most = 2.5 * thickest;
        true
    }
}

fn merit(values: &Values, settings: &Settings) -> f64 {
    values.volume / settings.volume + PRICE * values.limits.iter().map(|g| (-g).max(0.0)).sum::<f64>()
}

/// `None` if nothing holds the struts, or after a cancel.
pub fn size(
    case: &Case,
    layout: &Layout,
    shares: &[f64],
    settings: &Settings,
    effort: Effort,
    cx: &Context<'_>,
) -> Option<Sized> {
    let frame = Frame::new(case, layout);
    let (n, bars) = (frame.variables(), layout.bars.len());
    let stress: Vec<f64> = shares.iter().map(|s| s * settings.stress).collect();
    let limits = Limits {
        stress: &stress,
        buckling: settings.buckling,
        unit: 0.5 * settings.far,
    };
    // Every variable in about the same unit
    let unit: Vec<f64> = (0..n)
        .map(|x| if x < n - bars { settings.far } else { settings.thick })
        .collect();
    let mut x = vec![0.0; n];
    for (free, p) in frame.free().iter().zip(&layout.joints) {
        (0..3).for_each(|d| free[d].into_iter().for_each(|i| x[i] = p[d] / settings.far));
    }
    let (mut low, mut high) = (x.clone(), x.clone());
    low.iter_mut().for_each(|x| *x -= effort.reach);
    high.iter_mut().for_each(|x| *x += effort.reach);
    // A joint that came closer to a plane than this would touch its image, and beyond it is none of the share.
    let beside = 0.5 * settings.least / settings.far;
    for i in frame
        .free()
        .iter()
        .flat_map(|free| (0..3).filter(|d| case.planes[*d]).filter_map(|d| free[d]))
    {
        low[i] = low[i].max(beside).min(x[i]);
    }
    for (b, d) in layout.diameters.iter().enumerate() {
        let i = n - bars + b;
        (low[i], high[i]) = (settings.least / settings.thick, settings.most / settings.thick);
        x[i] = (d / settings.thick).clamp(low[i], high[i]);
    }
    let unpack = |x: &[f64]| {
        let mut joints = layout.joints.clone();
        for (free, p) in frame.free().iter().zip(&mut joints) {
            (0..3).for_each(|d| free[d].into_iter().for_each(|i| p[d] = x[i] * settings.far));
        }
        let diameters: Vec<f64> = x[n - bars..].iter().map(|d| d * settings.thick).collect();
        (joints, diameters)
    };
    let evaluate = |x: &[f64], slopes: bool| {
        let (joints, diameters): (Vec<Vec3>, Vec<f64>) = unpack(x);
        let (values, slopes) = frame.evaluate(&joints, &diameters, &limits, slopes)?;
        let slopes = slopes.map(|mut all| {
            all.volume
                .iter_mut()
                .zip(&unit)
                .for_each(|(s, u)| *s *= u / settings.volume);
            for row in all.limits.chunks_exact_mut(n) {
                row.iter_mut().zip(&unit).for_each(|(s, u)| *s *= u);
            }
            all
        });
        Some((values, slopes))
    };

    let (mut now, mut slopes) = evaluate(&x, true)?;
    let mut spent = 0;
    for round in 0..effort.rounds {
        let mut trust = effort.step / (1 + round) as f64;
        let mut before = vec![merit(&now, settings)];
        while spent < effort.iterations {
            spent += 1;
            cx.check_cancelled().ok()?;
            let of = slopes.as_ref()?;
            let worth = merit(&now, settings);
            let row = |k: usize| &of.limits[k * n..][..n];
            let mut better = None;
            while trust > 5e-4 {
                let plan = |values: &dyn Fn(usize) -> f64| {
                    let (mut rows, mut limit) = (vec![], vec![]);
                    for (k, number) in of.near.iter().enumerate() {
                        let value = values(k);
                        // No step within reach breaks the others.
                        if value.min(now.limits[*number]) < trust * row(k).iter().map(|x| x.abs()).sum::<f64>() {
                            rows.extend_from_slice(row(k));
                            limit.push(-value);
                        }
                    }
                    let from: Vec<f64> = (0..n).map(|i| (low[i] - x[i]).max(-trust)).collect();
                    let to: Vec<f64> = (0..n).map(|i| (high[i] - x[i]).min(trust)).collect();
                    let step = minimize(&of.volume, &rows, &limit, PRICE, &from, &to)?;
                    let next: Vec<f64> = (0..n).map(|i| (x[i] + step[i]).clamp(low[i], high[i])).collect();
                    let (values, _) = evaluate(&next, false)?;
                    Some((merit(&values, settings), next, values))
                };
                let first = plan(&|k| now.limits[of.near[k]]);
                let mut best = first;
                if let Some((value, next, values)) = &best {
                    let step: Vec<f64> = next.iter().zip(&x).map(|(a, b)| a - b).collect();
                    let promised = worth - now.volume / settings.volume - dot(&of.volume, &step);
                    if *value > worth - 0.3 * promised {
                        // The limits are curved: once more with what the step really gave.
                        let curved = plan(&|k| values.limits[of.near[k]] - dot(row(k), &step));
                        if curved.as_ref().is_some_and(|c| c.0 < *value) {
                            best = curved;
                        }
                    }
                }
                if let Some((value, next, _)) = best
                    && value < worth - 1e-7
                {
                    better = Some(next);
                    trust = (1.6 * trust).min(0.4);
                    break;
                }
                trust /= 2.5;
            }
            let Some(next) = better else {
                break;
            };
            x = next;
            (now, slopes) = evaluate(&x, true)?;
            before.push(merit(&now, settings));
            let gain = |steps: usize| before[before.len() - 1 - steps] - before[before.len() - 1];
            if before.len() > 8 && gain(7) < 3e-4 {
                break;
            }
            if before.len() > 6 && before[before.len() - 1] - 4.0 * gain(5) > effort.hopeless {
                spent = effort.iterations;
            }
        }
    }
    let (joints, diameters) = unpack(&x);
    let layout = Layout {
        joints,
        diameters,
        ..layout.clone()
    };
    Some(Sized {
        shares: shares.to_vec(),
        merit: merit(&now, settings) + price(case, &layout, settings.least),
        layout,
        broken: now.limits.iter().fold(0.0, |a, g| a.max(-g)),
        volume: now.volume,
        buckling: now.buckling,
    })
}
