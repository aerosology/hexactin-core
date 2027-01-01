//! How many threads compute an optimization fastest. The memory limits the solver, so all logical processors are often slower than a part
//! of them. Every number gives the same result, so nothing is computed twice to find out.

/// So long is measured with each number, and at least two iterations: shorter ones scatter too much.
const SAMPLE: f64 = 0.2;
/// What an iteration takes beside the solver, in iterations of that
const BESIDES_SOLVER: usize = 6;

/// Halves the number for as long as that is not slower.
pub struct Look {
    most: usize,
    in_use: usize,
    /// The fastest number so far and its seconds for each iteration of the solver
    best: (usize, f64),
    /// With the number in use: iterations, seconds and iterations of the solver. `None` until the first one, which also prepares the solver.
    taken: Option<(usize, f64, usize)>,
    ended: bool,
}

impl Look {
    pub fn new(most: usize) -> Self {
        Self {
            most,
            in_use: most,
            best: (most, f64::INFINITY),
            taken: None,
            ended: most == 1,
        }
    }

    /// From the beginning, for another size of the cells
    pub fn restart(&mut self) -> usize {
        *self = Self::new(self.most);
        self.in_use
    }

    /// After an iteration: the number for the next one
    pub fn took(&mut self, seconds: f64, solver_iterations: usize) -> usize {
        let Some((count, all_seconds, work)) = &mut self.taken else {
            self.taken = Some((0, 0.0, 0));
            return self.in_use;
        };
        (*count, *all_seconds, *work) = (
            *count + 1,
            *all_seconds + seconds,
            *work + solver_iterations + BESIDES_SOLVER,
        );
        if self.ended || *count < 2 || *all_seconds < SAMPLE {
            return self.in_use;
        }
        let cost = *all_seconds / *work as f64;
        self.taken = Some((0, 0.0, 0));
        let is_faster = cost <= self.best.1;
        if is_faster {
            self.best = (self.in_use, cost);
        }
        self.ended = !is_faster || self.in_use == 1;
        self.in_use = if self.ended { self.best.0 } else { self.in_use / 2 };
        self.in_use
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers in use, where an iteration of the solver takes as many seconds as `cost` says for the number.
    fn numbers(most: usize, cost: impl Fn(usize) -> f64) -> Vec<usize> {
        let mut look = Look::new(most);
        let mut all = vec![most];
        for n in 0..20 {
            // The first one is slow, and the solver needs more and more.
            let steps = 10 + n;
            let seconds = cost(all[n]) * (steps + 6) as f64 * if n == 0 { 9.0 } else { 1.0 };
            all.push(look.took(seconds, steps));
        }
        all
    }

    #[test]
    fn it_ends_with_the_fastest_number() {
        let memory_limits = |threads: usize| 0.1 * (1.0 / threads as f64 + 0.01 * threads as f64);
        let found = numbers(32, memory_limits);
        assert_eq!(found[..10], [32, 32, 32, 16, 16, 8, 8, 4, 4, 8]);
        assert!(found[9..].iter().all(|n| *n == 8));
        assert_eq!(numbers(8, |threads| 1.0 / threads as f64).last(), Some(&8));
        assert_eq!(numbers(6, |_| 1.0).last(), Some(&1));
        assert_eq!(numbers(1, |_| 1.0).last(), Some(&1));
    }

    #[test]
    fn short_iterations_are_measured_together() {
        // After the first one 17, 18 and so on ms, which are 0.2 s after ten of them.
        let found = numbers(4, |_| 1e-3);
        assert_eq!(found.iter().filter(|n| **n == 4).count(), 11);
    }

    #[test]
    fn another_size_of_the_cells_begins_anew() {
        let mut look = Look::new(4);
        assert_eq!([0; 3].map(|_| look.took(1.0, 10)), [4, 4, 2]);
        assert_eq!(look.restart(), 4);
        // Again the first iteration does not count.
        assert_eq!([0; 3].map(|_| look.took(1.0, 10)), [4, 4, 2]);
    }
}
