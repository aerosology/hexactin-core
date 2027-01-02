//! What a part made of struts is made of, so that a CAD file can have it without triangles.

use super::exact::{Exact, Line, Outline, write_zone};
use super::region::Region;
use super::shape::Rod;
use super::triangles::Triangles;
use crate::vector::Vec3;
use std::sync::Arc;

/// Seen from the middle of the part
#[derive(Clone, Debug, PartialEq)]
pub struct Form {
    pub middle: Vec3,
    pub planes: [bool; 3],
    /// Of the computed share: first so many struts, then what leads from them through the supports and loads
    pub struts: usize,
    pub rods: Vec<Rod>,
    /// What stays solid and is joined with the struts, what is cut out of both, what stays solid all the same, and so on in turns
    pub zones: Vec<Vec<Exact>>,
}

/// The first number, which tells how the others are to be read
const KIND: f64 = 1.0;

/// A zone before others took something away from it, and these others
fn whole(zone: &Region) -> (&Region, Vec<&Region>) {
    let (mut zone, mut others) = (zone, vec![]);
    while let Region::Less(of, without, _) = zone {
        others.push(without.as_ref());
        zone = of;
    }
    (zone, others)
}

/// `zones` of [`Form`] for those that take places away from each other: a later one counts more. `None` if one has no exact faces.
pub fn in_order(
    solid: &[Arc<Region>],
    empty: &[Arc<Region>],
    part: Option<&Triangles>,
    off: f64,
    beyond: f64,
) -> Option<Vec<Vec<Exact>>> {
    let all: Vec<_> = solid.iter().chain(empty).map(|zone| whole(zone)).collect();
    let is_empty = |n: usize| n >= solid.len();
    let mut later = vec![];
    for (n, (_, others)) in all.iter().enumerate() {
        for other in others {
            let is_it = |m: &usize| is_empty(*m) != is_empty(n) && all[*m].0.is_like(other, off);
            // What counts as free takes away from both and is none of them.
            later.push((n, (0..all.len()).find(is_it)?));
        }
    }
    let mut turn: Vec<usize> = (0..all.len()).map(|n| usize::from(is_empty(n))).collect();
    for _ in 0..=all.len() {
        let before = turn.clone();
        later.iter().for_each(|(n, m)| turn[*m] = turn[*m].max(turn[*n] + 1));
        if turn == before {
            let mut zones = vec![vec![]; turn.iter().max().map_or(0, |most| most + 1)];
            for (turn, (zone, _)) in turn.iter().zip(&all) {
                zones[*turn].extend(Exact::of(zone, part, off, beyond)?);
            }
            return Some(zones);
        }
    }
    None
}

struct Reader<'a>(std::slice::Iter<'a, f64>);

impl Reader<'_> {
    fn next(&mut self) -> Option<f64> {
        self.0.next().copied().filter(|x| x.is_finite())
    }

    fn all<const N: usize>(&mut self) -> Option<[f64; N]> {
        let mut all = [0.0; N];
        for x in &mut all {
            *x = self.next()?;
        }
        Some(all)
    }

    /// As many things as the next number tells
    fn list<T>(&mut self, mut one: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let count = self.next()?;
        // Each has at least a number.
        if !(0.0..=self.0.len() as f64).contains(&count) {
            return None;
        }
        (0..count as usize).map(|_| one(self)).collect()
    }
}

fn read_zone(from: &mut Reader<'_>) -> Option<Exact> {
    Some(match from.next()? {
        0.0 => Exact::Box {
            min: from.all()?,
            max: from.all()?,
            open: from.all()?,
        },
        1.0 => Exact::Round {
            ends: [from.all()?, from.all()?],
            radii: from.all()?,
            inner: from.next()?,
            open: from.all()?,
        },
        2.0 => {
            let (origin, axes) = (from.all()?, [from.all()?, from.all()?]);
            let depth = from.next()?;
            let lines = from.list(|from| {
                let corners = from.list(|from| from.all())?;
                if !corners.is_empty() {
                    return Some(Line::Corners(corners));
                }
                let [x, y, radius] = from.all()?;
                Some(Line::Circle { center: [x, y], radius })
            })?;
            Exact::Behind {
                outline: Outline { origin, axes, lines },
                depth,
            }
        }
        _ => return None,
    })
}

impl Form {
    /// As numbers, for a page to keep
    pub fn numbers(&self) -> Vec<f64> {
        let mut all = vec![KIND];
        all.extend(self.middle);
        all.extend(self.planes.map(|is| f64::from(u8::from(is))));
        all.extend([self.struts as f64, self.rods.len() as f64]);
        for rod in &self.rods {
            all.extend(rod.from.iter().chain(&rod.way));
            all.extend([rod.long, rod.radius, rod.ends[0], rod.ends[1]]);
        }
        all.push(self.zones.len() as f64);
        for zones in &self.zones {
            all.push(zones.len() as f64);
            zones.iter().for_each(|zone| write_zone(zone, true, &mut all));
        }
        all
    }

    /// `None` if these numbers are not those of a form.
    pub fn of_numbers(numbers: &[f64]) -> Option<Self> {
        let mut from = Reader(numbers.iter());
        if from.next()? != KIND {
            return None;
        }
        let form = Self {
            middle: from.all()?,
            planes: from.all()?.map(|x: f64| x != 0.0),
            struts: from.next()? as usize,
            rods: from.list(|from| {
                let (start, way) = (from.all()?, from.all()?);
                let [long, radius, a, b] = from.all()?;
                let is_body = long >= 0.0 && radius > 0.0 && a >= radius && b >= radius;
                is_body.then_some(Rod {
                    from: start,
                    way,
                    long,
                    radius,
                    ends: [a, b],
                })
            })?,
            zones: from.list(|from| from.list(read_zone))?,
        };
        from.0.as_slice().is_empty().then_some(form)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form() -> Form {
        let round = Exact::Round {
            ends: [[1.0, 2.0, 3.0], [1.0, 2.0, 9.0]],
            radii: [3.0, 2.0],
            inner: 0.5,
            open: [0.4, 0.0],
        };
        let outline = Outline {
            origin: [4.0, 5.0, 6.0],
            axes: [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            lines: vec![
                Line::Corners(vec![[0.0, 0.0], [9.0, 0.0], [0.0, 9.0]]),
                Line::Circle {
                    center: [2.0, 2.0],
                    radius: 0.5,
                },
            ],
        };
        Form {
            middle: [0.1, -0.2, 0.3],
            planes: [true, false, false],
            struts: 1,
            rods: vec![Rod::new([0.0; 3], [0.0, 3.0, 4.0], 0.5, [0.6, 0.5])],
            zones: vec![
                vec![Exact::Behind { outline, depth: 0.7 }],
                vec![Exact::Box {
                    min: [0.0; 3],
                    max: [1.0; 3],
                    open: [0.0, 0.1, 0.0, 0.0, 0.2, 0.0],
                }],
                vec![round.clone(), round],
            ],
        }
    }

    #[test]
    fn numbers_give_the_same_form_and_others_none() {
        let numbers = form().numbers();
        assert_eq!(Form::of_numbers(&numbers), Some(form()));
        for count in 0..numbers.len() {
            assert_eq!(Form::of_numbers(&numbers[..count]), None, "{count}");
        }
        for k in 0..numbers.len() {
            let mut other = numbers.clone();
            other[k] = f64::NAN;
            assert_eq!(Form::of_numbers(&other), None, "{k}");
        }
        assert_eq!(Form::of_numbers(&[&numbers[..], &[0.0]].concat()), None);
    }
}
