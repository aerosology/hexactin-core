use super::*;
use crate::job::CancelWord;
use crate::pool::NativePool;

/// Masses in a row between two walls, each on springs of its own along x, y and z: K = k (2, -1). Along z the springs are as along y.
struct Row {
    masses: Vec<f64>,
    /// K / k at the last mass, for each kind
    last: Vec<f64>,
    springs: [f64; 3],
    /// D u is this times the masses times u.
    excess: Option<f64>,
    solves: usize,
}

impl Row {
    /// K u
    fn held(&self, kind: usize, u: &[f64]) -> Vec<f64> {
        let n = self.masses.len();
        let own = |i: usize| if i + 1 < n { 2.0 } else { self.last[kind] };
        let at = |i: usize, c: usize| if i < n { u[3 * i + c] } else { 0.0 };
        let held = |i: usize, c: usize| own(i) * at(i, c) - at(i + 1, c) - at(i.wrapping_sub(1), c);
        (0..3 * n).map(|i| self.springs[i % 3] * held(i / 3, i % 3)).collect()
    }

    fn places(&self) -> Vec<[f64; 3]> {
        (0..self.masses.len()).map(|i| [i as f64, 0.0, 0.0]).collect()
    }
}

impl Part for Row {
    fn kinds(&self) -> usize {
        self.last.len()
    }

    fn displace(&mut self, _: &Context<'_>, kind: usize, force: &[f64], tolerance: f64) -> Result<Rough, JobError> {
        self.solves += 1;
        let n = self.masses.len();
        // As if each spring were up to so much softer or stiffer, which leaves as much missing everywhere
        let spring = |i: usize| 1.0 + 0.95 * tolerance * (i as f64).sin();
        let after = |i: usize| spring(i + 1) * if i + 1 < n { 1.0 } else { self.last[kind] - 1.0 };
        let mut u = vec![0.0; 3 * n];
        for c in 0..3 {
            // Forward and back
            let (mut upper, mut right) = (vec![0.0; n], vec![0.0; n]);
            for i in 0..n {
                let (above, before) = if i > 0 {
                    (upper[i - 1], right[i - 1])
                } else {
                    (0.0, 0.0)
                };
                let pivot = spring(i) * (1.0 + above) + after(i);
                upper[i] = -after(i) / pivot;
                right[i] = (force[3 * i + c] / self.springs[c] + spring(i) * before) / pivot;
            }
            for i in (0..n).rev() {
                let next = if i + 1 < n { u[3 * (i + 1) + c] } else { 0.0 };
                u[3 * i + c] = right[i] - upper[i] * next;
            }
        }
        let held = self.held(kind, &u);
        let left = force.iter().zip(held).map(|(force, held)| force - held).collect();
        Ok(Rough { displacement: u, left })
    }

    fn forces(&self, _: &Context<'_>, _: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        Ok(u.iter().enumerate().map(|(i, u)| self.masses[i / 3] * u).collect())
    }

    fn excess(&self, cx: &Context<'_>, kind: usize, u: &[f64]) -> Result<Option<Vec<f64>>, JobError> {
        let Some(excess) = self.excess else {
            return Ok(None);
        };
        let masses = self.forces(cx, kind, u)?;
        Ok(Some(masses.into_iter().map(|x| excess * x).collect()))
    }
}

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn end(cx: &Context<'_>, row: &mut Row, search: &mut Search) -> Result<Vec<Found>, JobError> {
    let kinds = row.last.len();
    // Those that are kept, those of the round before, and new ones
    let most = search.wanted + BLOCK * (1 + kinds) + 2 * BLOCK.max(LOOKED_AT * kinds);
    loop {
        if let Some(found) = search.step(cx, row)? {
            return Ok(found);
        }
        assert!(search.kinds.iter().map(|kind| kind.vectors.len()).sum::<usize>() <= most);
    }
}

fn found(row: &mut Row, wanted: usize, least: f64, known: Vec<Known>) -> Vec<Found> {
    with(|cx| {
        let others = smooth_of_all_kinds(&row.places(), row.kinds()).unwrap();
        let mut search = Search::new(cx, row, (wanted, least), known, &others).unwrap();
        end(cx, row, &mut search).unwrap()
    })
}

fn with_known_ones(row: &mut Row, known: Vec<Known>) -> Vec<Found> {
    with(|cx| {
        let mut search = Search::new(cx, row, (1, 0.0), known, &[]).unwrap();
        end(cx, row, &mut search).unwrap()
    })
}

#[test]
fn the_largest_values_are_found_also_if_two_are_the_same_and_in_every_unit() {
    let n = 200;
    for unit in [1.0, 1e-12, 1e9] {
        let mut row = Row {
            masses: vec![unit; n],
            last: vec![2.0],
            springs: [5.0, 1.0, 1.0],
            excess: None,
            solves: 0,
        };
        // m / k (2 - 2 cos(j π / (n + 1)))⁻¹
        let value = |j: usize, k: f64| {
            let half = (j as f64 * std::f64::consts::PI / (2 * (n + 1)) as f64).sin();
            unit / (4.0 * k * half * half)
        };
        let exact = [
            value(1, 1.0),
            value(1, 1.0),
            value(2, 1.0),
            value(2, 1.0),
            value(1, 5.0),
        ];
        let all = found(&mut row, 5, 0.0, vec![]);
        assert_eq!(all.len(), 5);
        for (one, exact) in all.iter().zip(exact) {
            assert!((one.value / exact - 1.0).abs() < 1e-4, "{} {exact}", one.value);
        }
        let first = found(&mut row, 1, 0.0, vec![]);
        assert!(first.len() == 1 && (first[0].value / exact[0] - 1.0).abs() < 1e-4);
        // None is as large as this, and that is known sooner.
        let before = row.solves;
        assert!(found(&mut row, 1, 30.0 * exact[0], vec![]).is_empty());
        assert!(row.solves - before <= 2 * BLOCK + 3);
    }
}

#[test]
fn a_known_movement_shortens_the_search_and_hides_nothing() {
    let n = 200;
    let mut row = Row {
        masses: (0..n).map(|i| 1.0 + 0.5 * (i as f64).cos()).collect(),
        last: vec![2.0],
        springs: [1.0, 1.3, 1.6],
        excess: None,
        solves: 0,
    };
    let known = |row: &Row, movement: Vec<f64>| Known {
        kind: 0,
        held: row.held(0, &movement),
        movement,
    };
    let without = found(&mut row, 1, 0.0, vec![]);
    let solves = row.solves;
    // One along z, where nothing of the slowest one is
    let along_z = (0..3 * n).map(|i| if i % 3 == 2 { 1.0 } else { 0.0 }).collect();
    let along_z = known(&row, along_z);
    let with = found(&mut row, 1, 0.0, vec![along_z]);
    assert!((with[0].value / without[0].value - 1.0).abs() < 1e-5);
    // Of a part that differs a little
    row.masses.iter_mut().step_by(2).for_each(|mass| *mass *= 1.1);
    let exact = found(&mut row, 1, 0.0, vec![])[0].value;
    row.solves = 0;
    let before = known(&row, without[0].shape.clone());
    let with = with_known_ones(&mut row, vec![before]);
    assert!((with[0].value / exact - 1.0).abs() < 1e-5);
    assert!(row.solves < solves / 2, "{} {solves}", row.solves);
}

/// As from one design to the next, where the values are added up by a high power of their share of the largest
#[test]
fn movements_that_count_for_little_are_not_looked_at_again() {
    let n = 200;
    let mut row = Row {
        masses: (0..n).map(|i| 1.0 + 0.5 * (i as f64).cos()).collect(),
        last: vec![1.0, 3.0],
        springs: [1.0, 1.3, 1.6],
        excess: None,
        solves: 0,
    };
    let others = smooth_of_all_kinds(&row.places(), 2).unwrap();
    let (mut with_others, mut with_known) = (0, 0);
    let mut before = found(&mut row, 4, 0.0, vec![]);
    for round in 1..=6 {
        let step = |i: usize| 1.0 + 0.1 * ((i * round) as f64).sin();
        row.masses.iter_mut().enumerate().for_each(|(i, mass)| *mass *= step(i));
        let exact = found(&mut row, 1, 0.0, vec![])[0].value;
        for (others, solves) in [(&others[..], &mut with_others), (&[], &mut with_known)] {
            let known = before.iter().map(|one| Known {
                kind: one.kind,
                held: row.held(one.kind, &one.shape),
                movement: one.shape.clone(),
            });
            let known = known.collect();
            row.solves = 0;
            before = with(|cx| {
                let search = Search::new(cx, &row, (4, 0.0), known, others).unwrap();
                end(cx, &mut row, &mut search.rough(0.001, |share| share.powi(8))).unwrap()
            });
            *solves += row.solves;
            assert!((before[0].value / exact - 1.0).abs() < 1e-3);
        }
    }
    assert!(with_others <= 110 && with_known <= 30, "{with_others} {with_known}");
}

/// The other half of the row moves like this one, or the other way.
#[test]
fn a_half_has_the_values_of_the_whole_in_two_kinds_of_movements() {
    let n = 200;
    let mass = |i: usize| 1.0 + 0.5 * (i as f64).cos();
    let whole = (0..n).map(|i| mass(i.min(n - 1 - i))).collect();
    let [mut whole, mut half] = [(whole, vec![2.0]), ((0..n / 2).map(mass).collect(), vec![1.0, 3.0])].map(
        |(masses, last): (Vec<f64>, Vec<f64>)| Row {
            masses,
            last,
            springs: [1.0, 1.3, 1.6],
            excess: None,
            solves: 0,
        },
    );
    let [all, of_half] = [&mut whole, &mut half].map(|row| found(row, 6, 0.0, vec![]));
    assert_eq!(of_half.len(), 6);
    for (one, other) in all.iter().zip(&of_half) {
        assert!(
            (one.value / other.value - 1.0).abs() < 1e-4,
            "{} {}",
            one.value,
            other.value
        );
    }
    assert!([0, 1].iter().all(|kind| of_half.iter().any(|one| one.kind == *kind)));
    // Each takes half the work. Without the movements of the round before, a search with few vectors takes longer.
    assert!(
        half.solves <= whole.solves + whole.solves / 2 && whole.solves <= 180,
        "{} {}",
        half.solves,
        whole.solves
    );
}

/// Of masses of 1 on springs of 1: 1 / ω² of the vibration number `j`
fn of_even_row(n: usize, j: usize) -> f64 {
    let half = (j as f64 * std::f64::consts::PI / (2 * (n + 1)) as f64).sin();
    1.0 / (4.0 * half * half)
}

#[test]
fn an_excess_of_stiffness_is_left_out_of_the_values() {
    let n = 30;
    let lowest = 1.0 / of_even_row(n, 1);
    for excess in [0.5 * lowest, -3.0 * lowest] {
        let mut row = Row {
            masses: vec![1.0; n],
            last: vec![2.0],
            springs: [1.0; 3],
            excess: Some(excess),
            solves: 0,
        };
        let all = found(&mut row, 6, 0.0, vec![]);
        for (i, one) in all.iter().enumerate() {
            // u = value · (ω² - excess) u
            let exact = 1.0 / (1.0 / of_even_row(n, i / 3 + 1) - excess);
            assert!((one.value / exact - 1.0).abs() < 1e-4, "{} {exact}", one.value);
        }
        assert_eq!(all.len(), 6);
    }
}

#[test]
fn a_second_beginning_finds_what_shares_nothing_with_the_first() {
    let n = 30;
    let mut row = Row {
        masses: vec![1.0; n],
        last: vec![2.0],
        springs: [1.0, 1.0, 1.5],
        excess: None,
        solves: 0,
    };
    let along_z = (0..3 * n).map(|i| (i % 3 * i) as f64 * f64::from(u8::from(i % 3 == 2)));
    let from = [(0, along_z.collect())];
    let values = with(|cx| {
        let of = |search: Search, row: &mut Row| end(cx, row, &mut { search }).unwrap()[0].value;
        let search = |row: &Row| Search::new(cx, row, (1, 0.0), vec![], &from).unwrap();
        let once = of(search(&row), &mut row);
        [once, of(search(&row).among_many(), &mut row)]
    });
    for (value, spring) in values.iter().zip([1.5, 1.0]) {
        let exact = of_even_row(n, 1) / spring;
        assert!((value / exact - 1.0).abs() < 1e-4, "{value} {exact}");
    }
}

#[test]
fn a_search_among_many_without_an_end_tells_about_where_the_next_value_is() {
    let n = 30;
    let mut row = Row {
        masses: vec![1.0; n],
        last: vec![2.0],
        springs: [1.0; 3],
        excess: None,
        solves: 0,
    };
    with(|cx| {
        let start: Vec<f64> = (0..3 * n).map(|i| i as f64).collect();
        let search = |row: &Row| {
            Search::new(cx, row, (1, 0.0), vec![], &[(0, start.clone())])
                .unwrap()
                .exact(0.0)
        };
        let mut among_many = search(&row).among_many();
        assert!(end(cx, &mut row, &mut among_many).unwrap().is_empty());
        assert!((among_many.open().unwrap() / of_even_row(n, 1) - 1.0).abs() < 1e-6);
        let mut exact = search(&row);
        assert!(matches!(
            end(cx, &mut row, &mut exact),
            Err(JobError::NotConverged { .. })
        ));
    });
}

/// The values of one kind of movements, from all of its springs and masses at once
fn of_all_masses(row: &Row, kind: usize) -> Vec<f64> {
    let n = row.masses.len();
    let held = |i: usize, j: usize| match i.abs_diff(j) {
        0 if i + 1 == n => row.last[kind],
        0 => 2.0,
        1 => -1.0,
        _ => 0.0,
    };
    let held = eigen(&(0..n).map(|i| (0..n).map(|j| held(i, j)).collect()).collect::<Vec<_>>());
    let between = |(a, x): &(f64, Vec<f64>), (b, y): &(f64, Vec<f64>)| {
        let all = row.masses.iter().zip(x.iter().zip(y));
        all.map(|(mass, (x, y))| mass * x * y).sum::<f64>() / (a * b).sqrt()
    };
    let masses: Vec<Vec<f64>> = held
        .iter()
        .map(|one| held.iter().map(|other| between(one, other)).collect())
        .collect();
    let values = eigen(&masses).into_iter();
    values.flat_map(|(value, _)| row.springs.map(|k| value / k)).collect()
}

/// The values of all kinds, the largest first
fn of_all_kinds(row: &Row) -> Vec<f64> {
    let mut all: Vec<f64> = (0..row.last.len()).flat_map(|kind| of_all_masses(row, kind)).collect();
    all.sort_by(|a, b| b.total_cmp(a));
    all
}

/// After the first steps the largest value of a kind can look far too low.
#[test]
fn no_kind_of_movements_is_forgotten_in_any_symmetric_row() {
    let mut random = random();
    for n in 0..1500 {
        let mut between = |low: f64, high: f64| low * (high / low).powf(0.5 * (random() + 1.0));
        let mut row = Row {
            masses: (0..20).map(|_| between(0.05, 20.0)).collect(),
            last: (0..2 + n % 3).map(|_| between(1.0, 20.0)).collect(),
            springs: [(); 3].map(|_| between(0.5, 2.0)),
            excess: None,
            solves: 0,
        };
        let exact = of_all_kinds(&row);
        let wanted = 1 + n / 3 % 4;
        let all = found(&mut row, wanted, 0.0, vec![]);
        assert_eq!(all.len(), wanted);
        for (one, exact) in all.iter().zip(&exact) {
            assert!((one.value / exact - 1.0).abs() < EXACT, "{n}: {} {exact}", one.value);
        }
    }
}

/// Of rows with a few heavy masses, the search first takes the wrong kind for the one with the largest value.
#[test]
fn no_kind_is_left_out_that_seems_to_be_smaller_at_first() {
    let mut random = random();
    for n in 0..300 {
        let mut random = || 0.5 * (random() + 1.0);
        let masses: Vec<f64> = (0..40).map(|_| random().powi(12)).collect();
        let last: Vec<f64> = (0..4).map(|_| 1.0 + 0.1 * random()).collect();
        let row = |last: Vec<f64>| Row {
            masses: masses.clone(),
            last,
            springs: [1.0, 1.01, 1.02],
            excess: None,
            solves: 0,
        };
        let largest = |last: Vec<f64>| found(&mut row(last), 1, 0.0, vec![])[0].value;
        let each = last.iter().map(|one| largest(vec![*one])).fold(0.0, f64::max);
        let all = largest(last.clone());
        assert!((all / each - 1.0).abs() < EXACT, "{n}: {all} {each}");
        let mut row = row(last);
        let others = smooth_of_all_kinds(&row.places(), 4).unwrap();
        let all = with(|cx| {
            let search = Search::new(cx, &row, (4, 0.0), vec![], &others).unwrap();
            end(cx, &mut row, &mut search.rough(0.03, |share| share.powi(8))).unwrap()
        });
        assert!((all[0].value / each - 1.0).abs() < 0.01, "{n}: {} {each}", all[0].value);
    }
}

/// Searches as for buckling, and compares with all values of the row, the largest first. None may be missing unless the search says so.
fn all_above_are_found(row: &mut Row, exact: &[f64], least: f64) {
    with(|cx| {
        let others = smooth_of_all_kinds(&row.places(), row.kinds()).unwrap();
        let search = Search::new(cx, row, (3, least), vec![], &others).unwrap();
        let mut search = search.exact(0.01).among_many();
        let all = end(cx, row, &mut search).unwrap();
        let above = exact.iter().take(3).filter(|value| **value > least);
        assert!(
            all.len() == above.clone().count() || search.open().is_some(),
            "{least} {:?}",
            &exact[..3]
        );
        for (one, exact) in all.iter().zip(above) {
            assert!((one.value / exact - 1.0).abs() < 0.01, "{} {exact}", one.value);
        }
    });
}

/// With masses of both signs, as the stress of a part that buckles has them, and a least value anywhere between the largest ones
#[test]
fn no_value_above_the_least_is_missing_among_many_below_it() {
    let mut random = random();
    for n in 0..400 {
        let mut random = || 0.5 * (random() + 1.0);
        let positive = [0.1, 0.3, 0.6][n % 3];
        let mut mass = || (random().powi(4), if random() < positive { 1.0 } else { -1.0 });
        let masses = (0..20).map(|_| mass()).map(|(mass, sign)| mass * sign).collect();
        let mut row = Row {
            masses,
            last: (0..1 + n / 3 % 4).map(|_| 1.0 + 0.1 * random()).collect(),
            springs: [1.0, 1.0 + 0.5 * random(), 1.0 + 0.5 * random()],
            excess: None,
            solves: 0,
        };
        let exact = of_all_kinds(&row);
        let above = (4.0 * random()) as usize;
        let high = if above == 0 { 2.0 * exact[0] } else { exact[above - 1] };
        let low = exact[above].max(0.0);
        if high > 1.05 * low {
            all_above_are_found(&mut row, &exact, low + (0.2 + 0.6 * random()) * (high - low));
        }
    }
}

/// Of these rows the search has looked at everything when it begins again.
#[test]
fn a_second_beginning_works_also_with_nothing_left_to_ask_for() {
    let rows: [(&[f64], [f64; 3], f64); 3] = [
        (&[-2.0, 4.0, -3.0, -5.0], [4.0, 2.0, 3.0], 3.0),
        (&[8.0, 1.0, -1.0], [3.0, 5.0, 2.0], 5.0),
        (&[0.0, 3.0, 10.0], [2.0, 3.0, 4.0], 6.0),
    ];
    for (masses, last, least) in rows {
        let mut row = Row {
            masses: masses.to_vec(),
            last: last.to_vec(),
            springs: [1.0, 1.0, 2.0],
            excess: None,
            solves: 0,
        };
        let exact = of_all_kinds(&row);
        all_above_are_found(&mut row, &exact, least);
    }
}
