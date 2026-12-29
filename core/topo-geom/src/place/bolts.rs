//! The bolts of a condition: where they hold a part, and the contacts under head and nut.

use super::bolt::{Ring, drilled, no_seat};
use super::shape::Shape;
use super::zone::ROUNDING;
use super::{Body, Checked, FaceCondition, Pieces, held};
use crate::Surface;
use crate::memory::make_room;
use crate::vector::Vec3;
use topo_core::job::{Context, JobError};
use topo_core::problem::{Contact, FaceSpring, PAIRS, Problem};

pub struct Bolts {
    pub bands: Vec<(Pieces, [f64; 3])>,
    pub heads: Vec<Head>,
}

/// Or a nut
pub struct Head {
    pub on: Seat,
    pub stiffness: [f64; 3],
    /// The direction in which the part pushes on it
    pub push: Vec3,
}

pub enum Seat {
    OnFaces(Pieces),
    /// On the bottom of a pocket in the part, which has no faces there.
    Sunk(Sunk),
}

pub struct Sunk {
    pub floor: Vec<[Vec3; 3]>,
    /// Stays empty.
    pub pocket: Body,
    pub axis: usize,
    /// Where the pocket begins and ends along the axis
    from: f64,
    to: f64,
}

impl Sunk {
    /// Whether something here along the axis lies in the part of the hole that the pocket takes.
    pub fn is_beyond(&self, x: f64) -> bool {
        // As in the pocket itself
        (x - self.from) / (self.to - self.from) >= -ROUNDING
    }

    /// Whether the pocket lies on the side with the larger coordinates.
    pub fn is_up(&self) -> bool {
        self.to > self.from
    }
}

/// Those of the conditions that are bolts.
pub fn bolts(
    surface: &Surface,
    shape: &Shape,
    conditions: &[Checked<'_>],
    cx: &Context<'_>,
) -> Result<Vec<Option<Bolts>>, JobError> {
    let bolts = |one: &Checked<'_>| match one.condition {
        FaceCondition::Bolt { head, ends, .. } => Bolts::new(surface, shape, one, *head, *ends, cx).map(Some),
        _ => Ok(None),
    };
    conditions.iter().map(bolts).collect()
}

pub fn pockets(bolts: &[Option<Bolts>]) -> Vec<Body> {
    let heads = bolts.iter().flatten().flat_map(|b| &b.heads);
    let pocket = |head: &Head| match &head.on {
        Seat::OnFaces(_) => None,
        Seat::Sunk(sunk) => Some(sunk.pocket),
    };
    heads.filter_map(pocket).collect()
}

impl Bolts {
    fn new(
        surface: &Surface,
        shape: &Shape,
        condition: &Checked<'_>,
        head: Option<f64>,
        ends: [bool; 2],
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let stretch = condition.spot.as_ref().map(|(spot, _)| spot);
        let named = |e| match e {
            JobError::BadInput(what) => JobError::BadInput(format!("{}: {what}", condition.place)),
            other => other,
        };
        let (mut bands, mut heads) = (vec![], vec![]);
        for drilled in drilled(surface, shape, &condition.triangles, stretch, cx).map_err(named)? {
            let hole = &drilled.hole;
            let axis = hole.axis;
            if !(0..2).any(|end| ends[end] && hole.has_seat(end)) {
                return Err(named(no_seat(hole)));
            }
            bands.push((drilled.band(shape)?, held([0, 1, 2].map(|d| d != axis))));
            for end in (0..2).filter(|end| ends[*end] && hole.has_seat(*end)) {
                let mut push = [0.0; 3];
                push[axis] = if end == 0 { -1.0 } else { 1.0 };
                let on = match drilled.ring(shape, end, head).map_err(named)? {
                    Ring::OnFaces(pieces) => Seat::OnFaces(pieces),
                    Ring::Sunk(floor) => Seat::Sunk(Sunk {
                        floor,
                        pocket: hole.pocket(end, hole.head_radius(end, head)),
                        axis,
                        from: hole.ends[end],
                        to: hole.wall[end],
                    }),
                };
                let stiffness = held([0, 1, 2].map(|d| d == axis));
                heads.push(Head { on, stiffness, push });
            }
        }
        Ok(Self { bands, heads })
    }
}

/// Contacts with the mean displacement of each piece only. The mean decides whether a piece holds, so nothing else may
/// carry a force: otherwise the search for those that hold might not end.
pub fn add_contacts(problem: &mut Problem, springs: Vec<FaceSpring>, push: [f64; 3]) -> Result<(), JobError> {
    make_room(&mut problem.contacts, springs.len())?;
    let contacts = springs.into_iter().map(|mut spring| {
        let weights = spring.matrix().map(|row| row.iter().sum::<f64>());
        let area: f64 = weights.iter().sum();
        spring.shape = PAIRS.map(|(i, j)| weights[i] * weights[j] / area);
        Contact { spring, push }
    });
    problem.contacts.extend(contacts);
    Ok(())
}

/// Refuses a head with less than half of what lies under it, as other pockets empty the rest.
pub fn check_floor(all: &[FaceSpring], left: &[FaceSpring], place: &str) -> Result<(), JobError> {
    let area = |springs: &[FaceSpring]| -> f64 { springs.iter().flat_map(|s| s.matrix()).flatten().sum() };
    if !left.is_empty() && area(left) >= 0.5 * area(all) {
        return Ok(());
    }
    Err(JobError::BadInput(format!(
        "{place}: the part has nothing under the head at this depth for cells of this size"
    )))
}
