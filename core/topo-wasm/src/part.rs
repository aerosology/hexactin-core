//! The grid around the open part, a part with its conditions put together call by call, and the surface of its result.

use crate::arrays::{Float64Array, Uint8Array, Uint32Array, float64, uint8, uint32};
use crate::{Failure, bad, context, grid, triple};
use std::sync::Arc;
use topo_core::discretization::{CellKind, Grid, Mesh};
use topo_core::job::try_vec;
use topo_core::mesh::{Match, turns_of};
use topo_core::problem::{Aim, Material, Zone};
use topo_core::symmetry::{Loads, Turn};
use topo_geom::place::{
    Allowed, Body, FaceCondition, Hole, Mass, Per, Plan, Spot, Swinging, cubes, holes, plan, plan_layer, symmetries,
    turns,
};
use topo_geom::run::PartInGrid;
use topo_geom::{AtNodes, Surface, Volume, iso_surface, msh, vtu};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct GridPlan(Plan);

impl GridPlan {
    pub(crate) fn new(
        surface: &Surface,
        cell: f64,
        chosen: &[u8],
        coarse_start: bool,
        id: u32,
    ) -> Result<Self, Failure> {
        Ok(Self(plan(
            surface,
            cell,
            &chosen_turns(chosen)?,
            coarse_start,
            &context(id),
        )?))
    }

    pub(crate) fn of_layer(surface: &Surface, cell: f64, chosen: &[u8], id: u32) -> Result<Self, Failure> {
        Ok(Self(plan_layer(surface, cell, &chosen_turns(chosen)?, &context(id))?))
    }

    /// The part keeps its own mesh with so many cells; the grid only shows it.
    pub(crate) fn of_mesh(grid: Grid, cells: usize) -> Self {
        Self(Plan {
            grid,
            cells,
            thin: vec![],
        })
    }
}

#[wasm_bindgen]
impl GridPlan {
    pub fn grid_cells(&self) -> Vec<f64> {
        self.0.grid.cells.map(|c| c as f64).to_vec()
    }

    pub fn size(&self) -> Vec<f64> {
        self.0.grid.size.to_vec()
    }

    pub fn origin(&self) -> Vec<f64> {
        self.0.grid.origin.to_vec()
    }

    /// Cells that lie in the part, wholly or partly.
    pub fn cells(&self) -> usize {
        self.0.cells
    }

    pub fn thin(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.0.thin)
    }
}

/// As a `Vec` an array too large for the memory would end the instance instead of being refused.
pub(crate) fn numbers(values: &js_sys::Uint32Array) -> Result<Vec<u32>, Failure> {
    let mut copy = try_vec(0, values.length() as usize)?;
    values.copy_to(&mut copy);
    Ok(copy)
}

pub(crate) fn copied(values: &js_sys::Float32Array) -> Result<Vec<f32>, Failure> {
    let mut copy = try_vec(0.0, values.length() as usize)?;
    values.copy_to(&mut copy);
    Ok(copy)
}

fn threes(length: u32, name: &str) -> Result<usize, Failure> {
    if length.is_multiple_of(3) {
        Ok(length as usize / 3)
    } else {
        Err(bad(&format!("the {name} of the surface need three values each")))
    }
}

pub(crate) fn surface(points: &js_sys::Float64Array, triangles: &js_sys::Uint32Array) -> Result<Surface, Failure> {
    let mut surface = Surface {
        points: try_vec([0.0; 3], threes(points.length(), "points")?)?,
        triangles: try_vec([0; 3], threes(triangles.length(), "triangles")?)?,
    };
    points.copy_to(surface.points.as_flattened_mut());
    triangles.copy_to(surface.triangles.as_flattened_mut());
    Ok(surface)
}

/// From, to and radius of each pocket
pub(crate) fn bodies(pockets: &[f64]) -> Result<Vec<Body>, Failure> {
    let (pockets, rest) = pockets.as_chunks::<7>();
    if !rest.is_empty() {
        return Err(bad("each pocket needs two places and a radius"));
    }
    let pockets = pockets.iter().map(|[a, b, c, d, e, f, radius]| Body::Cylinder {
        from: [*a, *b, *c],
        to: [*d, *e, *f],
        radius: *radius,
    });
    Ok(pockets.collect())
}

/// The round holes whose walls the triangles `wall` are, as one step that the job `id` can cancel; with `from` and
/// `to` of that stretch of them, as in `between`. 19 numbers each: the
/// axis (0, 1 or 2), the center, the radius, both ends along the axis, for each end 1 if a flat face lies around it,
/// for each end how wide the hole gets there and where along the axis, for each end 1 if it widens in a cone,
/// for each end 1 if it lies inside the hole, and both ends of the whole hole.
#[wasm_bindgen]
pub fn find_holes(
    id: u32,
    points: &js_sys::Float64Array,
    triangles: &js_sys::Uint32Array,
    wall: &js_sys::Uint32Array,
    from: Option<Vec<f64>>,
    to: Option<Vec<f64>>,
) -> Result<Vec<f64>, Failure> {
    let stretch = from.zip(to).map(|(from, to)| stretch(&from, &to)).transpose()?;
    let found = holes(
        &surface(points, triangles)?,
        &numbers(wall)?,
        stretch.as_ref(),
        &context(id),
    )?;
    let all = |h: Hole| {
        let ([x, y, z], [low, high]) = (h.center, h.ends);
        let [flat_low, flat_high] = h.flat.map(f64::from);
        let [cone_low, cone_high] = h.cones.map(f64::from);
        let [sunk_low, sunk_high] = h.sunk.map(f64::from);
        let [[wide_low, rim_low], [wide_high, rim_high]] = h.rims;
        [
            h.axis as f64,
            x,
            y,
            z,
            h.radius,
            low,
            high,
            flat_low,
            flat_high,
            wide_low,
            rim_low,
            wide_high,
            rim_high,
            cone_low,
            cone_high,
            sunk_low,
            sunk_high,
            h.wall[0],
            h.wall[1],
        ]
    };
    Ok(found.into_iter().flat_map(all).collect())
}

fn stretch(from: &[f64], to: &[f64]) -> Result<Spot, Failure> {
    Ok(Spot::Stretch {
        from: triple(from, "start")?,
        to: triple(to, "end")?,
    })
}

#[wasm_bindgen]
pub struct IsoSurface(pub(crate) Surface);

#[wasm_bindgen]
impl IsoSurface {
    /// One step that the job `id` can cancel. The grid is as in `GridProblem`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        id: u32,
        cells: &[u32],
        size: &[f64],
        origin: &[f64],
        density: &js_sys::Float32Array,
        level: f64,
    ) -> Result<Self, Failure> {
        let grid = grid(cells, size, origin)?;
        Ok(Self(iso_surface(&grid, &copied(density)?, level, &context(id))?))
    }

    pub fn points(&self) -> Result<Float64Array, Failure> {
        float64(self.0.points.as_flattened())
    }

    pub fn triangles(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.triangles.as_flattened())
    }
}

/// By their numbers in `topo_geom::place::turns`.
pub(crate) fn chosen_turns(numbers: &[u8]) -> Result<Vec<Turn>, Failure> {
    let turn = |n: &u8| turns().get(usize::from(*n)).copied();
    let known = numbers.iter().map(turn).collect::<Option<_>>();
    known.ok_or_else(|| bad("there is no symmetry with this number"))
}

pub(crate) fn symmetry_numbers(found: [Allowed; 12]) -> Vec<u8> {
    let number = |allowed| match allowed {
        Allowed::No => 0,
        Allowed::ByPart => 1,
        Allowed::ByAll => 2,
        Allowed::Reversing => 3,
        Allowed::ByEach => 4,
    };
    found.map(number).to_vec()
}

fn per(area: bool) -> Per {
    if area { Per::Area } else { Per::Total }
}

/// Put together call by call. Empty once a job has taken it.
#[wasm_bindgen]
pub struct PartProblem(Option<PartInGrid>);

#[wasm_bindgen]
impl PartProblem {
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &js_sys::Float64Array,
        triangles: &js_sys::Uint32Array,
        cells: &[u32],
        size: &[f64],
        origin: &[f64],
        young: f64,
        poisson: f64,
    ) -> Result<Self, Failure> {
        let grid = grid(cells, size, origin)?;
        Ok(Self(Some(PartInGrid {
            surface: surface(points, triangles)?,
            volume: None,
            grid,
            material: Material { young, poisson },
            conditions: Vec::new(),
            together: Vec::new(),
            weights: Vec::new(),
            worst: false,
            swinging: None,
            chosen: Vec::new(),
            mirror_each: false,
            half: [None; 3],
        })))
    }

    /// Computes on the mesh of the part, as `OpenPart` has given it out; the grid then only shows the density.
    pub fn on_mesh(
        &mut self,
        points: &js_sys::Float64Array,
        cell_sizes: &js_sys::Uint32Array,
        nodes: &js_sys::Uint32Array,
        node_of_point: &js_sys::Uint32Array,
        cell_of_triangle: &js_sys::Uint32Array,
    ) -> Result<(), Failure> {
        let mut own = try_vec([0.0; 3], threes(points.length(), "points")?)?;
        points.copy_to(own.as_flattened_mut());
        let sizes = numbers(cell_sizes)?;
        let mut kinds = try_vec(CellKind::Tetrahedron, sizes.len())?;
        for (kind, size) in kinds.iter_mut().zip(sizes) {
            *kind = match size {
                4 => CellKind::Tetrahedron,
                5 => CellKind::Pyramid,
                6 => CellKind::Prism,
                8 => CellKind::Hexahedron,
                other => return Err(bad(&format!("there are no cells with {other} nodes"))),
            };
        }
        let volume = Volume {
            mesh: Mesh {
                points: own,
                kinds,
                nodes: numbers(nodes)?,
            },
            node_of_point: numbers(node_of_point)?,
            cell_of_triangle: numbers(cell_of_triangle)?,
            ..Volume::default()
        };
        self.0.as_mut().ok_or_else(taken)?.volume = Some(volume);
        Ok(())
    }

    /// Adds a load of the forces with these numbers, counted from 0 in the order they were added. Without any all forces
    /// are one load. An optimization needs a `weight` for each.
    pub fn act_together(&mut self, forces: Vec<usize>, weight: Option<f64>) -> Result<(), Failure> {
        let part = self.0.as_mut().ok_or_else(taken)?;
        part.together.push(forces);
        part.weights.extend(weight);
        Ok(())
    }

    /// The highest compliance of these loads, each times its weight, is to become small instead of their mean.
    pub fn worst(&mut self) -> Result<(), Failure> {
        self.0.as_mut().ok_or_else(taken)?.worst = true;
        Ok(())
    }

    /// The natural frequencies count. `masses`: mass, x, y and z of each, for which `pulls` has a total force of 1 along x on its faces
    pub fn swinging(&mut self, density: f64, masses: &[f64], pulls: &mut PartProblem) -> Result<(), Failure> {
        self.0.as_mut().ok_or_else(taken)?.swinging = Some(swinging_of(density, masses, pulls)?);
        Ok(())
    }

    /// Keeps the design symmetric, by the numbers of `topo_geom::place::turns`, and computes only the share of the grid
    /// or the mesh that it takes.
    pub fn keep_symmetric(&mut self, chosen: &[u8]) -> Result<(), Failure> {
        self.0.as_mut().ok_or_else(taken)?.chosen = chosen_turns(chosen)?;
        Ok(())
    }

    /// A mirroring may keep some of the loads and reverse others, and still only a share is computed.
    pub fn mirror_each(&mut self) -> Result<(), Failure> {
        self.0.as_mut().ok_or_else(taken)?.mirror_each = true;
        Ok(())
    }

    /// Places only the half with the smaller coordinates along x, y and z for itself, whose forces go on beyond the plane
    /// kept (1) or reversed (2); 0 is the whole.
    pub fn half(&mut self, along: &[u8]) -> Result<(), Failure> {
        let like = |n: &u8| match n {
            0 => Some(None),
            1 => Some(Some(Loads::Kept)),
            2 => Some(Some(Loads::Reversed)),
            _ => None,
        };
        let half: Option<Vec<_>> = along.iter().map(like).collect();
        let half = half.and_then(|all| all.try_into().ok());
        self.0.as_mut().ok_or_else(taken)?.half = half.ok_or_else(|| bad("a half needs three numbers from 0 to 2"))?;
        Ok(())
    }

    /// For each of `topo_geom::place::turns`: 0 if the part does not have this symmetry, 1 if its loads and supports do
    /// not share it, 2 if they do, 3 if the supports do and the loads are reversed, 4 if
    /// each load is kept or reversed, but not all alike. One step that the job `id` can cancel. The grid does not matter.
    pub fn symmetries(&self, id: u32) -> Result<Vec<u8>, Failure> {
        let PartInGrid {
            surface,
            conditions,
            together,
            ..
        } = self.0.as_ref().ok_or_else(taken)?;
        Ok(symmetry_numbers(symmetries(
            surface,
            conditions,
            together,
            &context(id),
        )?))
    }

    /// For each of the `chosen` turns: 0 if the mesh of the part does not fall onto itself, 1 if it does but none of its
    /// cells can be left out, 2 if they can. Empty without a mesh.
    pub fn mesh_symmetries(&self, id: u32, chosen: &[u8]) -> Result<Vec<u8>, Failure> {
        let Some(volume) = &self.0.as_ref().ok_or_else(taken)?.volume else {
            return Ok(vec![]);
        };
        let fits = turns_of(&volume.mesh, &chosen_turns(chosen)?, &context(id))?;
        let number = |fit| match fit {
            Match::No => 0,
            Match::Whole => 1,
            Match::Divided => 2,
        };
        Ok(fits.into_iter().map(number).collect())
    }

    /// Its mesh, or without one the cells of the grid that lie in the part, as a file: `.msh`, or `.vtu` with what
    /// is given for each node of the mesh or the grid, the `displacement` as x, y, z. One step that the job `id` can cancel.
    pub fn mesh_file(
        &self,
        id: u32,
        as_vtu: bool,
        density: Option<js_sys::Float32Array>,
        stress: Option<js_sys::Float32Array>,
        displacement: Option<js_sys::Float32Array>,
    ) -> Result<Uint8Array, Failure> {
        let cx = context(id);
        let part = self.0.as_ref().ok_or_else(taken)?;
        let own = |values: Option<js_sys::Float32Array>| values.map(|v| copied(&v)).transpose();
        let mut shown = [own(density)?, own(stress)?, own(displacement)?];
        let taken_out;
        let mesh = if let Some(volume) = &part.volume {
            &volume.mesh
        } else {
            let (mesh, nodes) = cubes(&part.surface, &part.grid, &cx)?;
            for (values, each) in shown.iter_mut().zip([1, 1, 3]) {
                let Some(values) = values else { continue };
                if values.len() != each * part.grid.node_count() {
                    return Err(bad("the grid needs a value for each of its nodes"));
                }
                // Both are in the order of the grid, so none is read after it was written.
                for (to, n) in nodes.iter().enumerate() {
                    let from = each * *n as usize;
                    values.copy_within(from..from + each, each * to);
                }
                values.truncate(each * nodes.len());
            }
            taken_out = mesh;
            &taken_out
        };
        uint8(&if as_vtu {
            let [density, stress, displacement] = shown.each_ref().map(Option::as_deref);
            let at_nodes = AtNodes {
                density,
                stress,
                displacement,
            };
            vtu(mesh, at_nodes, &cx)?
        } else {
            msh(mesh, &cx)?
        })
    }

    /// Per volume, on the whole part
    pub fn body_force(&mut self, force: &[f64]) -> Result<(), Failure> {
        self.add(FaceCondition::BodyForce {
            force: triple(force, "force")?,
        })
    }

    pub fn fix(&mut self, triangles: &js_sys::Uint32Array, x: bool, y: bool, z: bool) -> Result<(), Failure> {
        self.add(FaceCondition::Fixed {
            triangles: numbers(triangles)?,
            components: [x, y, z],
        })
    }

    /// Three values, for all triangles together or `per_area`.
    pub fn force(&mut self, triangles: &js_sys::Uint32Array, force: &[f64], per_area: bool) -> Result<(), Failure> {
        self.add(FaceCondition::Force {
            triangles: numbers(triangles)?,
            force: triple(force, "force")?,
            per: per(per_area),
            aim: None,
        })
    }

    /// The whole force acts `at` a place that may lie beside the part.
    pub fn force_at(&mut self, triangles: &js_sys::Uint32Array, force: &[f64], at: &[f64]) -> Result<(), Failure> {
        self.add(FaceCondition::ForceAt {
            triangles: numbers(triangles)?,
            force: triple(force, "force")?,
            at: triple(at, "place of a force")?,
        })
    }

    /// Points in any direction, or turns around the axis `normal` (0 to 2) by ± `angle` degrees.
    pub fn turning_force(
        &mut self,
        triangles: &js_sys::Uint32Array,
        force: &[f64],
        per_area: bool,
        normal: Option<usize>,
        angle: f64,
    ) -> Result<(), Failure> {
        self.add(FaceCondition::Force {
            triangles: numbers(triangles)?,
            force: triple(force, "force")?,
            per: per(per_area),
            aim: Some(normal.map_or(Aim::Any, |normal| Aim::Around { normal, angle })),
        })
    }

    /// The output of a mechanism, which moves in `direction` as far as it can.
    pub fn output(&mut self, triangles: &js_sys::Uint32Array, direction: &[f64]) -> Result<(), Failure> {
        self.add(FaceCondition::Output {
            triangles: numbers(triangles)?,
            direction: triple(direction, "direction")?,
        })
    }

    /// Along x, y and z, for all triangles together or `per_area`.
    pub fn spring(
        &mut self,
        triangles: &js_sys::Uint32Array,
        stiffness: &[f64],
        per_area: bool,
    ) -> Result<(), Failure> {
        self.add(FaceCondition::Spring {
            triangles: numbers(triangles)?,
            stiffness: triple(stiffness, "spring stiffness")?,
            per: per(per_area),
        })
    }

    /// `head` is the diameter of head and nut, without one twice that of the hole or as wide as its countersink. They
    /// push at the end with the smaller coordinate if `low` and at the other if `high`.
    pub fn bolt(
        &mut self,
        triangles: &js_sys::Uint32Array,
        head: Option<f64>,
        low: bool,
        high: bool,
    ) -> Result<(), Failure> {
        self.add(FaceCondition::Bolt {
            triangles: numbers(triangles)?,
            head,
            ends: [low, high],
        })
    }

    /// The condition added last then acts on what lies at most `radius` away from `center` only.
    pub fn within(&mut self, center: &[f64], radius: f64) -> Result<(), Failure> {
        let center = triple(center, "center")?;
        self.limit(Spot::Ball { center, radius })
    }

    /// The condition added last then acts only on what lies between the planes through both points, across the line from
    /// one to the other.
    pub fn between(&mut self, from: &[f64], to: &[f64]) -> Result<(), Failure> {
        self.limit(stretch(from, to)?)
    }

    pub fn solid(&mut self, triangles: &js_sys::Uint32Array, depth: f64, straight: bool) -> Result<(), Failure> {
        self.zone(triangles, depth, straight, Zone::Solid)
    }

    pub fn void(&mut self, triangles: &js_sys::Uint32Array, depth: f64, straight: bool) -> Result<(), Failure> {
        self.zone(triangles, depth, straight, Zone::Void)
    }

    /// Solid or else void; the three smallest and the three largest coordinates.
    pub fn zone_in_box(&mut self, solid: bool, min: &[f64], max: &[f64]) -> Result<(), Failure> {
        let (min, max) = (triple(min, "corner")?, triple(max, "corner")?);
        self.zone_in(solid, Body::Box { min, max })
    }

    /// `from` and `to` are the centers of both ends.
    pub fn zone_in_cylinder(&mut self, solid: bool, from: &[f64], to: &[f64], radius: f64) -> Result<(), Failure> {
        let (from, to) = (triple(from, "end")?, triple(to, "end")?);
        self.zone_in(solid, Body::Cylinder { from, to, radius })
    }

    /// `low` and `high` are the radii at `from` and `to`.
    pub fn zone_in_cone(&mut self, solid: bool, from: &[f64], to: &[f64], low: f64, high: f64) -> Result<(), Failure> {
        let (from, to) = (triple(from, "end")?, triple(to, "end")?);
        let radii = [low, high];
        self.zone_in(solid, Body::Cone { from, to, radii })
    }

    /// What a closed surface encloses.
    pub fn zone_inside(
        &mut self,
        solid: bool,
        points: &js_sys::Float64Array,
        triangles: &js_sys::Uint32Array,
    ) -> Result<(), Failure> {
        self.add(FaceCondition::ZoneInside {
            surface: Arc::new(surface(points, triangles)?),
            zone: zone_of(solid),
        })
    }
}

impl PartProblem {
    fn zone(&mut self, triangles: &js_sys::Uint32Array, depth: f64, straight: bool, zone: Zone) -> Result<(), Failure> {
        self.add(FaceCondition::Zone {
            triangles: numbers(triangles)?,
            depth,
            straight,
            zone,
        })
    }

    fn zone_in(&mut self, solid: bool, body: Body) -> Result<(), Failure> {
        self.add(FaceCondition::ZoneIn {
            body,
            zone: zone_of(solid),
        })
    }

    fn limit(&mut self, spot: Spot) -> Result<(), Failure> {
        let conditions = &mut self.0.as_mut().ok_or_else(taken)?.conditions;
        let condition = Box::new(
            conditions
                .pop()
                .ok_or_else(|| bad("a part of the faces needs its condition first"))?,
        );
        conditions.push(FaceCondition::Within { spot, condition });
        Ok(())
    }

    fn add(&mut self, condition: FaceCondition) -> Result<(), Failure> {
        self.0.as_mut().ok_or_else(taken)?.conditions.push(condition);
        Ok(())
    }

    pub(crate) fn take(&mut self) -> Result<PartInGrid, Failure> {
        self.0.take().ok_or_else(taken)
    }
}

fn zone_of(solid: bool) -> Zone {
    if solid { Zone::Solid } else { Zone::Void }
}

fn taken() -> Failure {
    bad("another job has taken this part")
}

/// `masses`: mass, x, y and z of each, for which `pulls` has a total force of 1 along x on its faces
pub fn swinging_of(density: f64, masses: &[f64], pulls: &mut PartProblem) -> Result<Swinging, Failure> {
    let (masses, rest) = masses.as_chunks::<4>();
    let pulls = pulls.take()?.conditions;
    if !rest.is_empty() || pulls.len() != masses.len() {
        return Err(bad("each mass needs its place and its faces"));
    }
    let masses = masses.iter().zip(pulls).map(|([mass, x, y, z], pull)| Mass {
        mass: *mass,
        at: [*x, *y, *z],
        pull,
    });
    Ok(Swinging {
        density,
        masses: masses.collect(),
    })
}
