//! Fixed cubes that hang together, and what their supports hold.

use super::pads::{Part, faces};
use super::thin::{Cubes, Kind};
use super::triangles::Triangles;
use crate::memory::{Table, number_of, push};
use crate::place::lever::add_inertia;
use crate::place::{FaceCondition, Hole};
use crate::vector::{Vec3, add, scale, sub};
use std::collections::BTreeSet;
use std::sync::Arc;
use topo_core::job::{Context, JobError, try_vec};

pub struct Contact {
    pub condition: usize,
    /// As far as the condition acts on them
    pub triangles: Arc<Triangles>,
    pub area: f64,
    pub is_loaded: bool,
    /// That a bolt goes through, which has a contact of its own for each
    pub hole: Option<Hole>,
    /// Another one on the same faces before it
    pub twin: Option<usize>,
    /// All triangles of the condition in order, each with the piece that it hangs together with
    pub pieces: Arc<Vec<(u32, u32)>>,
}

/// The cubes of a pad that touch the faces of a condition
#[derive(Clone, Copy)]
pub struct Touch {
    pub count: f64,
    pub sum: Vec3,
    pub min: Vec3,
    pub max: Vec3,
    /// About the middle of the part
    pub inertia: [Vec3; 3],
}

impl Default for Touch {
    fn default() -> Self {
        Self {
            count: 0.0,
            sum: [0.0; 3],
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
            inertia: [[0.0; 3]; 3],
        }
    }
}

impl Touch {
    pub fn add(&mut self, p: Vec3) {
        self.count += 1.0;
        self.sum = add(self.sum, p);
        self.reach(p, p);
        add_inertia(&mut self.inertia, p, 1.0);
    }

    pub fn reach(&mut self, min: Vec3, max: Vec3) {
        for d in 0..3 {
            self.min[d] = self.min[d].min(min[d]);
            self.max[d] = self.max[d].max(max[d]);
        }
    }

    pub fn join(&mut self, other: &Self) {
        self.count += other.count;
        self.reach(other.min, other.max);
        self.sum = add(self.sum, other.sum);
        for (to, from) in self.inertia.iter_mut().zip(other.inertia) {
            *to = add(*to, from);
        }
    }

    pub fn center(&self) -> Vec3 {
        scale(self.sum, 1.0 / self.count)
    }

    /// About its own center
    pub fn inertia(&self) -> [Vec3; 3] {
        let mut own = self.inertia;
        add_inertia(&mut own, self.center(), -self.count);
        own
    }
}

/// Fixed cubes that hang together
pub struct Group {
    pub all: Touch,
    /// Those of them that are in the part however the struts are: in solid zones and under loads
    pub stays: Touch,
    /// For each contact
    pub contacts: Vec<Touch>,
    /// Which solid zones it has cubes in
    pub zones: Vec<bool>,
    /// The triangles of supports and loads near it, as contact and number in the surface
    pub near: BTreeSet<(usize, u32)>,
}

impl Group {
    pub fn new(contacts: usize, zones: usize) -> Self {
        Self {
            all: Touch::default(),
            stays: Touch::default(),
            contacts: vec![Touch::default(); contacts],
            zones: vec![false; zones],
            near: BTreeSet::new(),
        }
    }

    /// What a strut that ends here may come close to: all of each face that it touches, but no other face of the same condition. Sorted.
    pub fn sides(&self, contacts: &[Contact]) -> Vec<u32> {
        let mut all = vec![];
        for (c, contact) in contacts.iter().enumerate() {
            let pieces = &contact.pieces;
            let near = self.near.range((c, 0)..(c + 1, 0));
            let found = near.filter_map(|(_, t)| pieces.binary_search_by_key(t, |(t, _)| *t).ok());
            let touched: BTreeSet<u32> = found.map(|n| pieces[n].1).collect();
            all.extend(
                pieces
                    .iter()
                    .filter(|(_, piece)| touched.contains(piece))
                    .map(|(t, _)| *t),
            );
        }
        all.sort_unstable();
        all.dedup();
        all
    }

    /// Which displacements and rotations its supports hold. What holds a direction holds a rotation that moves it along that direction,
    /// so all that holds the direction together has to be wide enough across.
    pub fn held(&self, part: &Part<'_>, contacts: &[Contact], edge: f64) -> [bool; 6] {
        // Around what holds each direction
        let mut holding = [Touch::default(); 3];
        for (contact, touch) in contacts.iter().zip(&self.contacts) {
            if touch.count == 0.0 {
                continue;
            }
            match (faces(&part.conditions[contact.condition]).0, &contact.hole) {
                (FaceCondition::Fixed { components, .. }, _) => {
                    for d in (0..3).filter(|d| components[*d]) {
                        holding[d].reach(touch.min, touch.max);
                    }
                }
                (FaceCondition::Bolt { head, ends, .. }, Some(hole)) => {
                    // Across its axis a bolt holds the wall halfway through only, along it where a head lies on the part.
                    for d in (0..3).filter(|d| *d != hole.axis) {
                        holding[d].reach(hole.center, hole.center);
                    }
                    for end in (0..2).filter(|end| ends[*end] && hole.has_seat(*end)) {
                        let radius = hole.head_radius(end, *head);
                        let wide = [0, 1, 2].map(|d| if d == hole.axis { 0.0 } else { radius });
                        holding[hole.axis].reach(sub(hole.center, wide), add(hole.center, wide));
                    }
                }
                _ => {}
            }
        }
        let mut held = [false; 6];
        for (d, all) in holding.iter().enumerate() {
            held[d] = all.max[d] >= all.min[d];
            for axis in (0..3).filter(|axis| *axis != d) {
                let across = 3 - d - axis;
                held[3 + axis] |= all.max[across] - all.min[across] > 2.5 * edge;
            }
        }
        held
    }
}

/// The fixed cubes in order, and the group of each
pub fn labels(cubes: &Cubes) -> Result<Vec<(u32, u32)>, JobError> {
    let mut of: Table<u32> = Table::default();
    let mut all = vec![];
    let mut groups = 0;
    for n in (0..cubes.kinds.len()).filter(|n| cubes.kinds[*n] == Kind::Fixed) {
        if of.contains_key(&(n as u32)) {
            continue;
        }
        number_of(&mut of, n as u32, groups)?;
        let mut new = vec![n];
        while let Some(n) = new.pop() {
            push(&mut all, (n as u32, groups))?;
            for m in cubes.around(n).filter(|m| cubes.kinds[*m] == Kind::Fixed) {
                if !of.contains_key(&(m as u32)) {
                    number_of(&mut of, m as u32, groups)?;
                    push(&mut new, m)?;
                }
            }
        }
        groups += 1;
    }
    all.sort_unstable();
    Ok(all)
}

/// Empties what joins nothing fixed.
pub fn drop_loose(cubes: &mut Cubes, cx: &Context<'_>) -> Result<(), JobError> {
    let mut reached = try_vec(false, cubes.kinds.len())?;
    let mut new = vec![];
    for n in (0..cubes.kinds.len()).filter(|n| cubes.kinds[*n] == Kind::Fixed) {
        reached[n] = true;
        push(&mut new, n as u32)?;
    }
    while let Some(n) = new.pop() {
        for m in cubes.around(n as usize) {
            if cubes.kinds[m] != Kind::Empty && !std::mem::replace(&mut reached[m], true) {
                push(&mut new, m as u32)?;
            }
        }
    }
    cx.check_cancelled()?;
    cubes
        .kinds
        .iter_mut()
        .zip(reached)
        .filter(|(_, r)| !r)
        .for_each(|(k, _)| *k = Kind::Empty);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Surface;
    use topo_core::discretization::Grid;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;
    use topo_core::problem::Material;

    /// On one pad: bolts through holes of radius 2 that stand 30 apart
    #[test]
    fn a_bolt_holds_along_itself_by_its_heads_only_and_never_about_itself() {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let surface = Surface {
            points: vec![],
            triangles: vec![],
        };
        let held = |ends: [bool; 2], middles: &[f64]| {
            let conditions = [FaceCondition::Bolt {
                triangles: vec![],
                head: None,
                ends,
            }];
            let part = Part {
                surface: &surface,
                conditions: &conditions,
                together: &[],
                grid: &Grid {
                    cells: [1; 3],
                    size: [1.0; 3],
                    origin: [0.0; 3],
                },
                density: &[],
                level: 0.5,
                plate: 1.0,
                material: Material {
                    young: 1.0,
                    poisson: 0.3,
                },
            };
            let contact = |middle: f64| Contact {
                condition: 0,
                triangles: Arc::new(Triangles::new(vec![[[0.0; 3]; 3]], vec![0], &cx).unwrap().unwrap()),
                area: 1.0,
                is_loaded: false,
                hole: Some(Hole {
                    axis: 2,
                    center: [middle, 0.0, 0.0],
                    radius: 2.0,
                    ends: [-4.0, 4.0],
                    wall: [-4.0, 4.0],
                    sunk: [false; 2],
                    rims: [[2.0, -4.0], [2.0, 4.0]],
                    flat: [true; 2],
                    cones: [false; 2],
                }),
                twin: None,
                pieces: Arc::default(),
            };
            let contacts: Vec<_> = middles.iter().map(|m| contact(*m)).collect();
            let mut group = Group::new(contacts.len(), 0);
            group.contacts.iter_mut().for_each(|touch| touch.add([0.0; 3]));
            group.held(&part, &contacts, 0.5)
        };
        let (yes, no) = (true, false);
        assert_eq!(held([yes, yes], &[0.0]), [yes, yes, yes, yes, yes, no]);
        assert_eq!(held([no, yes], &[0.0]), [yes, yes, yes, yes, yes, no]);
        assert_eq!(held([no, no], &[0.0]), [yes, yes, no, no, no, no]);
        assert_eq!(held([yes, yes], &[0.0, 30.0]), [yes; 6]);
        assert_eq!(held([no, no], &[0.0, 30.0]), [yes, yes, no, no, no, yes]);
    }
}
