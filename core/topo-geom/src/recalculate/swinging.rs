//! The lowest natural frequency of a result, on its mesh. Of a symmetric part only a share is computed, in each of the ways in which the share
//! beyond a plane may move: as the image of this one, or against it.

use super::conditions::{On, is_bolt, is_force};
use super::{LEVEL, Plane, Recalculation, Stage};
use crate::fitted::Fitted;
use crate::place::{Effect, FaceCondition, Swinging, place_on_mesh};
use crate::scan::bad;
use crate::vector::Vec3;
use crate::{Surface, Volume};
use topo_core::eigen::{Part, Search, smooth_of_all_kinds};
use topo_core::job::{Context, JobError, try_collect, try_vec};
use topo_core::masses::{Component, Masses};
use topo_core::mesh::Folded;
use topo_core::opt::{Optimization, Rough};
use topo_core::symmetry::{Image, Loads};

/// So far, in cells, a mass may be beside a plane, and as a share of the largest its nodes may differ, for both sides of it to swing alike
const SAME: f64 = 1e-6;

/// As many forces as a search has solved for when it seems to be half done; about right for a part without symmetry
const HALF_WAY: f64 = 8.0;

/// The part with the ways it may swing in as the kinds of movements
struct Swung {
    job: Optimization,
    folded: Option<Folded>,
    /// Of the material, at the computed nodes
    own: Masses,
    /// Of what it carries, at all nodes
    carried: Option<Masses>,
    ways: usize,
}

impl Part for Swung {
    fn kinds(&self) -> usize {
        self.ways
    }

    fn displace(&mut self, cx: &Context<'_>, way: usize, force: &[f64], tolerance: f64) -> Result<Rough, JobError> {
        let moved = self.job.displace_roughly(cx, way, force, tolerance)?;
        moved.ok_or_else(|| JobError::BadInput("the result can still move on its supports".into()))
    }

    fn forces(&self, cx: &Context<'_>, way: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut forces = self.own.on(cx.pool, u)?;
        let Some(carried) = &self.carried else {
            return Ok(forces);
        };
        let of_carried = match &self.folded {
            Some(folded) => {
                let whole = folded.unfold(u.as_chunks::<3>().0, way)?;
                folded.fold(&carried.on(cx.pool, whole.as_flattened())?, way)?
            }
            None => carried.on(cx.pool, u)?,
        };
        forces.iter_mut().zip(of_carried).for_each(|(to, f)| *to += f);
        Ok(forces)
    }
}

pub(super) struct Swing {
    part: Swung,
    search: Search,
    solved: usize,
    /// 1 / ω² of the slowest vibration
    slowest: f64,
}

impl Swing {
    /// Whether it is done
    pub fn step(&mut self, cx: &Context<'_>) -> Result<bool, JobError> {
        self.solved += 1;
        let found = self.search.step(cx, &mut self.part)?;
        self.slowest = found.iter().flatten().fold(0.0, |most, one| one.value.max(most));
        Ok(found.is_some())
    }

    pub fn fraction(&self) -> f64 {
        let solved = self.solved as f64 / self.part.ways as f64;
        solved / (solved + HALF_WAY)
    }

    pub fn frequency(&self) -> f64 {
        0.5 / (std::f64::consts::PI * self.slowest.sqrt())
    }
}

impl Recalculation {
    /// `surface` and `on`: of the first load, whose contacts hold here as well
    pub(super) fn swing(
        &self,
        swinging: &Swinging,
        fitted: &Fitted,
        surface: &Surface,
        on: On,
        cx: &Context<'_>,
    ) -> Result<Swing, JobError> {
        let Some(volume) = &fitted.part.volume else {
            return bad("the mesh is missing");
        };
        let mesh = &volume.mesh;
        let holds = |one: &&FaceCondition| !is_force(one) && !matches!(one, FaceCondition::BodyForce { .. });
        let supports: Vec<FaceCondition> = on.conditions.iter().filter(holds).cloned().collect();
        let components = self.components(swinging, fitted, (surface, volume, &supports), cx)?;
        // Which bolts push on the part depends on the load.
        let has_bolts = on.conditions.iter().any(is_bolt);
        if has_bolts && !self.has_load() {
            return bad("a bolt only pushes, and without a force nobody knows where: add one");
        }
        let (planes, conditions) = if has_bolts {
            (vec![], on.conditions)
        } else {
            let mut planes = self.planes(fitted, &on, 0, cx)?;
            planes.retain(|plane| {
                components
                    .iter()
                    .all(|one| is_alike(one, plane, &mesh.points, self.size))
            });
            (planes, supports)
        };
        let ways: Vec<Vec<Image>> = (0..1 << planes.len())
            .map(|way: usize| {
                let of = |(n, plane): (usize, &Plane)| Image {
                    loads: Some(if way >> n & 1 == 0 {
                        Loads::Kept
                    } else {
                        Loads::Reversed
                    }),
                    ..plane.image
                };
                planes.iter().enumerate().map(of).collect()
            })
            .collect();
        let folded = (!planes.is_empty())
            .then(|| Folded::by_load(mesh, &ways, cx))
            .transpose()?;
        drop(planes);
        let (mut problem, _) = place_on_mesh(surface, volume, self.material, &conditions, folded.as_ref(), true, cx)?;
        if !has_bolts {
            // It only says that all of the part counts.
            problem.load = match &folded {
                Some(folded) => {
                    let all = try_vec([1.0; 3], folded.mesh.points.len())?;
                    let of = |way| Ok(folded.unfold(&all, way)?.into_flattened());
                    (0..ways.len()).map(of).collect::<Result<Vec<_>, JobError>>()?.concat()
                }
                None => try_vec(1.0, 3 * mesh.points.len())?,
            };
        }
        let parameters = self.parameters(&problem);
        let whole = folded.as_ref().map_or(mesh, |f| &f.mesh);
        let (places, solid) = (try_collect(whole.points.iter().copied())?, Self::all_solid(whole)?);
        let mut job = match &folded {
            Some(folded) => Optimization::on_folded_mesh(mesh, folded, problem, parameters, Some(solid))?,
            None => Optimization::on_mesh(mesh, problem, parameters, Some(solid))?,
        };
        let mut own = job.place_density(cx, try_vec(1.0, places.len())?, LEVEL)?.of_nodes;
        own.iter_mut().for_each(|v| *v *= swinging.density);
        let carried = (!components.is_empty()).then(|| Masses::new(vec![], &mesh.points, &components));
        let part = Swung {
            job,
            folded,
            own: Masses::new(own, &places, &[])?,
            carried: carried.transpose()?,
            ways: ways.len(),
        };
        let movements = smooth_of_all_kinds(&places, ways.len())?;
        Ok(Swing {
            search: Search::new(cx, &part, (1, 0.0), vec![], &movements)?,
            part,
            solved: 0,
            slowest: 0.0,
        })
    }

    fn components(
        &self,
        swinging: &Swinging,
        fitted: &Fitted,
        (surface, volume, supports): (&Surface, &Volume, &[FaceCondition]),
        cx: &Context<'_>,
    ) -> Result<Vec<Component>, JobError> {
        let mut all = vec![];
        for one in swinging.masses.iter().filter(|one| one.mass > 0.0) {
            let Some(pull) = self.on_mesh(fitted, &one.pull).0 else {
                return bad("the result has nothing left of the faces that a mass is on");
            };
            // A force needs something that holds the part.
            let all_of_it = [supports, &[pull]].concat();
            let (problem, _) = place_on_mesh(surface, volume, self.material, &all_of_it, None, true, cx)?;
            let along = problem.load.as_chunks::<3>().0.iter().map(|f| f[0]);
            all.push(Component {
                mass: one.mass,
                at: one.at,
                shares: (0u32..).zip(along).filter(|(_, share)| *share > 0.0).collect(),
            });
        }
        Ok(all)
    }

    /// Without one only the frequency is found.
    fn has_load(&self) -> bool {
        let acts = |one: &FaceCondition| is_force(one) || matches!(one, FaceCondition::BodyForce { .. });
        self.loads.iter().any(|load| load.conditions.iter().any(acts))
    }

    /// After the mesh with the number of its size
    pub(super) fn after_swing(
        &mut self,
        number: usize,
        fitted: Box<Fitted>,
        mut swing: Box<Swing>,
        cx: &Context<'_>,
    ) -> Result<Stage, JobError> {
        Ok(if swing.step(cx)? {
            self.frequency = Some(swing.frequency());
            if self.has_load() {
                return Ok(Stage::Place(number, fitted, 0));
            }
            let nodes = fitted.part.volume.as_ref().map_or(0, |v| v.mesh.points.len());
            let still = [try_vec(0.0, nodes)?, try_vec(0.0, 3 * nodes)?];
            let effects = vec![Effect::None; self.loads[0].conditions.len()];
            self.keep(number, 0, fitted, still, effects, cx)?.unwrap_or(Stage::Done)
        } else {
            Stage::Swing(number, fitted, swing)
        })
    }
}

/// Whether what a mass does is the same on both sides of a plane
fn is_alike(one: &Component, plane: &Plane, points: &[Vec3], size: f64) -> bool {
    let off = |p: Vec3| p[plane.axis] - plane.at;
    let mut of_pair = vec![[0.0; 2]; plane.half.mesh.points.len()];
    for (node, share) in &one.shares {
        let off = off(points[*node as usize]);
        if off.abs() > SAME * size {
            of_pair[plane.half.computed_node(*node) as usize][usize::from(off > 0.0)] += share;
        }
    }
    let most = one.shares.iter().fold(0.0f64, |m, (_, share)| m.max(*share));
    off(one.at).abs() <= SAME * size && of_pair.iter().all(|[a, b]| (a - b).abs() <= SAME * most)
}
