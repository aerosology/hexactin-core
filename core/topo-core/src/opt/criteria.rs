//! The optimality criteria method, `optimality_criteria` in FEniTop's `optimize.py`.

use crate::pool::Pool;
use crate::problem::Zone;
use crate::vector::{change, lanes, largest, sum};

/// Of a cell.
#[inline(always)]
pub fn bounds(zone: Zone) -> (f64, f64) {
    match zone {
        Zone::Free => (0.0, 1.0),
        Zone::Solid => (0.99, 1.0),
        Zone::Void => (0.0, 0.01),
    }
}

/// One value per cell in each slice.
pub struct Update<'a> {
    /// Derivative of the compliance; overwritten.
    pub compliance: &'a mut [f64],
    pub volume: &'a [f64],
    pub zones: &'a [Zone],
    /// Volume fraction now, minus the one allowed.
    pub excess: f64,
    pub move_limit: f64,
}

impl Update<'_> {
    /// Returns the largest change.
    ///
    /// Every density is multiplied by √(gain / λ), where gain is the compliance saved per volume, within the move limit
    /// and the bounds. The multiplier λ is searched relative to the largest gain, so units, loads and mesh do not
    /// matter.
    pub fn apply(self, pool: &Pool, design: &mut [f64]) -> f64 {
        let Self {
            compliance,
            volume,
            zones,
            excess,
            move_limit,
        } = self;
        let len = design.len();
        let highest = largest(change(pool, [&mut *compliance], |piece, [gain]| {
            let mut most = 0.0;
            for (gain, volume) in gain.iter_mut().zip(&volume[piece]) {
                let g = -*gain / (volume + 1e-12);
                most = if g > most || g.is_nan() { g } else { most };
                // From here on the root of the gain; the search only changes its factor 1/√λ.
                *gain = if g > 0.0 { g.sqrt() } else { 0.0 };
            }
            most
        }));
        let root: &[f64] = compliance;
        // Without any gain every multiplier gives the same update.
        let scale = if highest > 0.0 && highest < f64::INFINITY {
            highest
        } else {
            1.0
        };

        let updated = |old: f64, root: f64, factor: f64, (low, high): (f64, f64)| {
            let share = root * factor;
            let new = old * if share > 1e-6 { share } else { 1e-6 };
            let new = if new < old + move_limit { new } else { old + move_limit };
            let new = if new < high { new } else { high };
            let new = if new > old - move_limit { new } else { old - move_limit };
            if new > low { new } else { low }
        };
        // At the upper end all material that may go is removed; the lower end is the largest gain times the precision
        // of a double.
        let (mut low, mut high) = (1e-16 * scale, 1e12 * scale);
        let mut factor = 0.0;
        while high > low * (1.0 + 1e-9) {
            let middle = low.sqrt() * high.sqrt();
            factor = 1.0 / middle.sqrt();
            let design = &*design;
            let added = sum(pool, len, |piece| {
                let (design, root) = (&design[piece.clone()], &root[piece.clone()]);
                let (volume, zones) = (&volume[piece.clone()], &zones[piece]);
                lanes(design.len(), |i| {
                    volume[i] * (updated(design[i], root[i], factor, bounds(zones[i])) - design[i])
                })
            });
            if excess + added > 0.0 {
                low = middle
            } else {
                high = middle
            }
        }
        largest(change(pool, [design], |piece, [design]| {
            let (root, zones) = (&root[piece.clone()], &zones[piece]);
            let mut most = 0.0;
            for (i, x) in design.iter_mut().enumerate() {
                let new = updated(*x, root[i], factor, bounds(zones[i]));
                let step = (new - *x).abs();
                most = if step > most || step.is_nan() { step } else { most };
                *x = new;
            }
            most
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOLUME: [f64; 5] = [0.2; 5];
    const FREE: [Zone; 5] = [Zone::Free; 5];

    fn update(gain: [f64; 5], zones: &[Zone], start: f64, allowed: f64) -> [f64; 5] {
        let mut design = [start; 5];
        let mut compliance = gain.map(|g| -g * 0.2);
        Update {
            compliance: &mut compliance,
            volume: &VOLUME,
            zones,
            excess: start - allowed,
            move_limit: 0.1,
        }
        .apply(&Pool::new(), &mut design);
        design
    }

    #[test]
    fn material_moves_to_the_gain_and_the_volume_is_met() {
        let design = update([1.0, 1.05, 1.1, 1.15, 1.2], &FREE, 0.5, 0.5);
        assert!(design.windows(2).all(|d| d[0] < d[1]), "{design:?}");
        assert!((design.iter().sum::<f64>() / 5.0 - 0.5).abs() < 1e-8);
        // Free densities follow √gain exactly.
        assert!((design[4] / design[0] - 1.2f64.sqrt()).abs() < 1e-9);
    }

    /// The Python version missed the volume as soon as the gain left a fixed range.
    #[test]
    fn the_size_of_the_gain_does_not_matter() {
        let gain = [1.0, 0.9, 0.3, 2.0, 0.0];
        let one = update(gain, &FREE, 0.5, 0.48);
        for scale in [1e-12, 1e-6, 1e6, 1e12] {
            for (x, one) in update(gain.map(|g| g * scale), &FREE, 0.5, 0.48).iter().zip(&one) {
                assert!((x - one).abs() < 1e-8, "{scale}: {x} {one}");
            }
        }
    }

    #[test]
    fn limits_and_zones_hold() {
        assert_eq!(update([1.0; 5], &FREE, 0.5, 0.9), [0.6; 5]);
        // One update leaves at least a millionth of a density, as in the reference.
        let empty = update([1.0; 5], &FREE, 0.05, 0.0);
        assert!(empty.iter().all(|x| (0.0..1e-7).contains(x)), "{empty:?}");
        // Where the optimization starts them: solid at 0.995 with material to go, void at 0.005 with material to come
        assert_eq!(update([1.0; 5], &[Zone::Solid; 5], 0.995, 0.0), [0.99; 5]);
        assert_eq!(update([1.0; 5], &[Zone::Void; 5], 0.005, 1.0), [0.01; 5]);
    }
}
