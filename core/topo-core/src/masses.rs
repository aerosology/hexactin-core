//! The masses that swing: those of the material at the nodes, and those of components that the part carries. A component is a point with a
//! mass that follows the nodes of its faces without stiffening them: it moves and turns with them as the rigid body does that fits their
//! movement best, each node weighted by its share of the faces.
//!
//! Written from R. D. Cook et al., "Concepts and Applications of Finite Element Analysis", 4th ed., Wiley 2002 (section 11.3, lumped masses),
//! and, for the fit, from the description of the element RBE3 in MSC Nastran, "Quick Reference Guide" (the forces on the component are spread
//! like those on a group of bolts). That the fit and the spreading are each other's transpose follows from the virtual work.

use crate::eigen::eigen;
use crate::job::{Context, JobError, room_for, try_collect, try_vec};
use crate::pool::Pool;
use crate::symmetry::{Mirrored, Turn};
use crate::vector::change;

type Vec3 = [f64; 3];

/// A direction in which the nodes spread less than this share of the farthest one does not say how the component turns about it.
const IN_LINE: f64 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    pub mass: f64,
    /// Its center of gravity, which may lie beside the part
    pub at: Vec3,
    /// Nodes at its faces and the share of each in them, not yet divided by their sum
    pub shares: Vec<(u32, f64)>,
}

struct Carried {
    mass: f64,
    /// Node, share, and the way from the middle of them all to the node
    nodes: Vec<(u32, f64, Vec3)>,
    /// From the middle to the component
    out: Vec3,
    /// From a moment to a turn
    turning: [Vec3; 3],
}

fn cross([a, b, c]: Vec3, [x, y, z]: Vec3) -> Vec3 {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}

impl Carried {
    fn new(component: &Component, places: &[Vec3]) -> Result<Self, JobError> {
        let all: f64 = component.shares.iter().map(|(_, share)| share).sum();
        if all.is_nan() || all <= 0.0 {
            return Err(JobError::BadInput("a mass is not joined to the part".into()));
        }
        let of = || {
            component
                .shares
                .iter()
                .map(|(node, share)| (*node, share / all, places[*node as usize]))
        };
        let middle = of().fold([0.0; 3], |sum: Vec3, (_, share, p)| {
            [0, 1, 2].map(|c| sum[c] + share * p[c])
        });
        let from = |p: Vec3| [0, 1, 2].map(|c| p[c] - middle[c]);
        let nodes: Vec<_> = of().map(|(node, share, p)| (node, share, from(p))).collect();
        let inertia = |a: usize, b: usize| {
            let one = |(_, share, r): &(u32, f64, Vec3)| {
                let long = if a == b { r.iter().map(|x| x * x).sum() } else { 0.0 };
                share * (long - r[a] * r[b])
            };
            nodes.iter().map(one).sum::<f64>()
        };
        let matrix: Vec<Vec<f64>> = (0..3).map(|a| (0..3).map(|b| inertia(a, b)).collect()).collect();
        let axes = eigen(&matrix);
        let least = IN_LINE * axes[0].0;
        let turning = |a: usize, b: usize| {
            let counts = axes.iter().filter(|(value, _)| *value > least);
            counts.map(|(value, v)| v[a] * v[b] / value).sum()
        };
        Ok(Self {
            mass: component.mass,
            out: from(component.at),
            turning: [0, 1, 2].map(|a| [0, 1, 2].map(|b| turning(a, b))),
            nodes,
        })
    }

    fn turned(&self, moment: Vec3) -> Vec3 {
        self.turning.map(|row| (0..3).map(|c| row[c] * moment[c]).sum())
    }

    /// Adds to `to` what the mass times the movement `u` of the nodes is, spread on these.
    fn add(&self, u: &[Vec3], to: &mut [Vec3]) {
        let (mut way, mut moment) = ([0.0; 3], [0.0; 3]);
        for (node, share, arm) in &self.nodes {
            let own = u[*node as usize];
            let about = cross(*arm, own);
            for c in 0..3 {
                way[c] += share * own[c];
                moment[c] += share * about[c];
            }
        }
        let swung = cross(self.turned(moment), self.out);
        let force = [0, 1, 2].map(|c| self.mass * (way[c] + swung[c]));
        let turn = self.turned(cross(self.out, force));
        for (node, share, arm) in &self.nodes {
            let about = cross(turn, *arm);
            let to = &mut to[*node as usize];
            (0..3).for_each(|c| to[c] += share * (force[c] + about[c]));
        }
    }
}

pub struct Masses {
    own: Vec<f64>,
    carried: Vec<Carried>,
}

impl Masses {
    /// `own`: that of the material at each node
    pub fn new(own: Vec<f64>, places: &[Vec3], components: &[Component]) -> Result<Self, JobError> {
        let carried = components.iter().filter(|one| one.mass > 0.0);
        Ok(Self {
            own,
            carried: carried.map(|one| Carried::new(one, places)).collect::<Result<_, _>>()?,
        })
    }

    /// M u, three values per node
    pub fn on(&self, pool: &Pool, u: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut forces = try_vec(0.0, u.len())?;
        let u = u.as_chunks::<3>().0;
        if !self.own.is_empty() {
            change(pool, [forces.as_chunks_mut::<3>().0], |piece, [to]| {
                for ((to, u), mass) in to.iter_mut().zip(&u[piece.clone()]).zip(&self.own[piece]) {
                    *to = u.map(|x| mass * x);
                }
            });
        }
        let to = forces.as_chunks_mut::<3>().0;
        for one in &self.carried {
            one.add(u, to);
        }
        Ok(forces)
    }
}

/// The nodes that the masses are on, of the whole part also where only a share is computed. The masses have numbers of their own for them.
#[derive(Default)]
pub(crate) struct Bearers {
    /// The number in the part of the one that stands for it, and what lays that there
    pub nodes: Vec<(u32, Turn)>,
    pub places: Vec<[f64; 3]>,
}

impl Bearers {
    /// Takes the nodes of these masses in. `find` gives for each number the one in the part, if it has any, what lays that there, and where
    /// that is.
    pub fn take(
        &mut self,
        carried: &[Component],
        find: impl Fn(u32) -> Option<(u32, Turn, [f64; 3])>,
    ) -> Result<Vec<Component>, JobError> {
        let mut all = room_for(carried.len())?;
        for one in carried {
            let mut shares = room_for(one.shares.len())?;
            for (node, share) in one.shares.iter().filter(|(_, share)| *share > 0.0) {
                if let Some((own, turn, place)) = find(*node) {
                    shares.push((self.nodes.len() as u32, *share));
                    self.nodes.push((own, turn));
                    self.places.push(place);
                }
            }
            if shares.is_empty() {
                return Err(JobError::BadInput("a mass is not joined to the part".into()));
            }
            all.push(Component { shares, ..one.clone() });
        }
        Ok(all)
    }

    /// Adds to the forces on a share what these masses do in a movement of this kind.
    pub fn add(
        &self,
        cx: &Context<'_>,
        masses: &Masses,
        kind: &Mirrored,
        u: &[f64],
        to: &mut [f64],
    ) -> Result<(), JobError> {
        let (u, to) = (u.as_chunks::<3>().0, to.as_chunks_mut::<3>().0);
        let whole = self.nodes.iter().map(|(node, turn)| {
            let image = turn.vector(u[*node as usize]);
            turn.under(kind).of(image)
        });
        let forces = masses.on(cx.pool, try_collect(whole)?.as_flattened())?;
        let copies = 1 << kind.iter().flatten().count();
        for ((node, turn), force) in self.nodes.iter().zip(forces.as_chunks::<3>().0) {
            let back = turn.under(kind).of(turn.back().vector(*force));
            let to = &mut to[*node as usize];
            (0..3).for_each(|c| to[c] += back[c] / f64::from(copies));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
