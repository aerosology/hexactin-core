//! How many cells lie in each stretch of a row, so that rows match where they meet.

/// Tries before the search gives up; it needs a few dozen for parts with some holes.
const TRIES: usize = 2_000_000;

/// Answers this close are equally good, and the first one is taken: the last digits of a file must not decide.
const SAME: f64 = 5e-3;

/// The whole numbers from 1 on that come closest to `lengths`, stretches counted in cells. Those of a pair in `equal`
/// are the same, and the two lists of each of `sums` add up to the same. None if there are none, or if they are not
/// found.
pub fn divide(lengths: &[f64], equal: &[[usize; 2]], sums: &[[Vec<usize>; 2]]) -> Option<Vec<usize>> {
    let mut same: Vec<usize> = (0..lengths.len()).collect();
    for [a, b] in equal {
        let (a, b) = (same[*a], same[*b]);
        same.iter_mut().filter(|s| **s == a.max(b)).for_each(|s| *s = a.min(b));
    }
    let mut equations: Vec<Vec<(usize, i64)>> = vec![];
    for [plus, minus] in sums {
        let mut factors = vec![0; lengths.len()];
        plus.iter().for_each(|i| factors[same[*i]] += 1);
        minus.iter().for_each(|i| factors[same[*i]] -= 1);
        let equation: Vec<_> = factors.into_iter().enumerate().filter(|(_, f)| *f != 0).collect();
        if !equation.is_empty() {
            equations.push(equation);
        }
    }
    // Stretches that share a sum follow each other, and each group is searched on its own.
    let mut found = vec![0; lengths.len()];
    let mut seen = vec![false; lengths.len()];
    for first in 0..lengths.len() {
        if same[first] != first || seen[first] {
            continue;
        }
        let mut order = vec![first];
        seen[first] = true;
        let mut next = 0;
        while next < order.len() {
            let own = order[next];
            for equation in equations.iter().filter(|e| e.iter().any(|(i, _)| *i == own)) {
                for (i, _) in equation {
                    if !std::mem::replace(&mut seen[*i], true) {
                        order.push(*i);
                    }
                }
            }
            next += 1;
        }
        let choices = order.iter().map(|i| choices(lengths, &same, *i)).collect();
        let place = |i: usize| order.iter().position(|o| *o == i);
        let sums = equations.iter().filter_map(|e| {
            let factors: Option<Vec<_>> = e.iter().map(|(i, f)| place(*i).map(|p| (p, *f))).collect();
            factors
        });
        let mut search = Search {
            choices,
            sums: sums.collect(),
            chosen: vec![],
            best: None,
            tries: 0,
        };
        search.next(0.0);
        let (_, best) = search.best?;
        order.iter().zip(best).for_each(|(i, count)| found[*i] = count);
    }
    Some(same.iter().map(|s| found[*s]).collect())
}

/// Numbers for the stretches that are the same as `i`, best first, with how far they are off.
fn choices(lengths: &[f64], same: &[usize], i: usize) -> Vec<(f64, usize)> {
    let own: Vec<f64> = (0..lengths.len())
        .filter(|k| same[*k] == i)
        .map(|k| lengths[k])
        .collect();
    let most = own.iter().fold(0.0f64, |m, l| m.max(*l));
    let off = |count: usize| {
        let each = own.iter().map(|l| (count as f64 - l).abs() / l.max(0.5));
        // So that of two equally good ones the smaller is taken, whatever the file rounds to.
        each.sum::<f64>() + 0.005 * count as f64 / most.max(0.5)
    };
    let mut choices: Vec<_> = (1..=(3.0 * most) as usize + 8)
        .map(|count| (off(count), count))
        .collect();
    choices.sort_by(|a, b| a.0.total_cmp(&b.0));
    choices
}

struct Search {
    choices: Vec<Vec<(f64, usize)>>,
    /// Each adds up to 0: place in `chosen` and factor.
    sums: Vec<Vec<(usize, i64)>>,
    chosen: Vec<usize>,
    best: Option<(f64, Vec<usize>)>,
    tries: usize,
}

impl Search {
    fn next(&mut self, off: f64) {
        let at = self.chosen.len();
        if at == self.choices.len() {
            self.best = Some((off, self.chosen.clone()));
            return;
        }
        for k in 0..self.choices[at].len() {
            let (more, count) = self.choices[at][k];
            self.tries += 1;
            let rest: f64 = self.choices[at + 1..].iter().map(|c| c[0].0).sum();
            if self
                .best
                .as_ref()
                .is_some_and(|(best, _)| off + more + rest > *best - SAME)
                || self.tries > TRIES
            {
                return;
            }
            self.chosen.push(count);
            if self.sums.iter().all(|sum| self.can_add_up(sum)) {
                self.next(off + more);
            }
            self.chosen.pop();
        }
    }

    fn can_add_up(&self, sum: &[(usize, i64)]) -> bool {
        let (mut least, mut most) = (0, 0);
        for (i, factor) in sum {
            let (low, high) = match self.chosen.get(*i) {
                Some(count) => (*count as i64, *count as i64),
                None => (1, self.choices[*i].len() as i64),
            };
            least += (factor * low).min(factor * high);
            most += (factor * low).max(factor * high);
        }
        least <= 0 && most >= 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretches_get_the_nearest_numbers_that_match() {
        assert_eq!(divide(&[2.2, 0.1, 7.6], &[], &[]), Some(vec![2, 1, 8]));
        // 3 + 2 cells would face 7: off by 0.6 / 3.4 + 0.6 / 2.4 + 0.1 / 6.9 this is the least.
        assert_eq!(
            divide(&[3.4, 2.4, 6.9], &[], &[[vec![0, 1], vec![2]]]),
            Some(vec![4, 3, 7])
        );
        assert_eq!(
            divide(&[3.0, 3.0, 5.0], &[[0, 1]], &[[vec![0, 1], vec![2]]]),
            Some(vec![3, 3, 6])
        );
        // Three sums in a chain
        let chain = [[vec![0], vec![1, 2]], [vec![2], vec![3]], [vec![3, 4], vec![5]]];
        let found = divide(&[6.0, 2.0, 2.0, 2.0, 2.0, 6.0], &[], &chain).unwrap();
        assert!(found[0] == found[1] + found[2] && found[2] == found[3] && found[3] + found[4] == found[5]);
        assert_eq!(divide(&[1.0, 1.0], &[], &[[vec![0, 1], vec![0]]]), None);
    }
}
