use super::enclosed::Enclosed;
use super::groups::sags;
use super::shape::Shape;
use super::zone::Reach;
use super::{
    Acts, Body, Checked, FaceCondition, On, Per, Seat, Sunk, acts, add_contacts, all_void, area, bolts, check_floor,
    held, pockets, reaches_nothing,
};
use crate::memory::{CHUNK, make_room, numbered, push, room_for};
use crate::mesh::{key, measure, side_of, sides};
use crate::scan::bad;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use crate::weld::join;
use crate::{Surface, Volume};
use std::collections::BTreeSet;
use topo_core::discretization::{CellKind, Mesh};
use topo_core::job::{Context, JobError, try_vec};
use topo_core::math;
use topo_core::mesh::Folded;
use topo_core::problem::{FaceSpring, Material, PAIRS, Problem, Turning, Zone};

/// Puts conditions on the faces of a part onto its own mesh. Where a condition has one triangle of a side of a cell,
/// the whole side counts, except for bolts. Supports and springs go to the nodes. A zone has the cells that touch its
/// faces, and those whose center is at most its depth away. A spot is met exactly instead. A head inside a hole sits on
/// the sides of cells that its pocket, whole cells as well, leaves there.
///
/// With `folded`, zones and held nodes count for their images as well, and no load goes there into a void zone.
///
/// Of a result, `is_result`, a body may be left that nothing holds: it weighs nothing. In a part that is a mistake.
///
/// Surface and volume may come from the page: what does not fit together is refused.
pub fn place_on_mesh(
    surface: &Surface,
    volume: &Volume,
    material: Material,
    conditions: &[FaceCondition],
    folded: Option<&Folded>,
    is_result: bool,
    cx: &Context<'_>,
) -> Result<(Problem, Acts), JobError> {
    cx.check_cancelled()?;
    let own = OwnMesh::new(surface, volume)?;
    let mesh = &volume.mesh;
    let shape = Shape::new(surface, cx)?;
    let conditions = Checked::new(conditions, &shape, cx)?;

    let nodes = mesh.points.len();
    let mut problem = Problem::new(material, mesh.kinds.len(), nodes)?;
    let mut all_acts = Acts::new(material.young, &conditions, &shape);
    for one in &conditions {
        own.add_zone(&shape, one, &mut problem.zones, cx)?;
    }
    let bolts = bolts(surface, &shape, &conditions, cx)?;
    let pockets = pockets(&bolts);
    for pocket in &pockets {
        for (cell, zone) in problem.zones.iter_mut().enumerate() {
            if pocket.has(own.center(cell)) {
                *zone = Zone::Void;
            }
        }
    }
    if let Some(folded) = folded {
        folded.join_zones(&mut problem.zones)?;
    }
    let zones = problem.zones.clone();
    let is_void = |cell: u32| zones[cell as usize] == Zone::Void;
    for (n, (one, bolts)) in conditions.iter().zip(&bolts).enumerate() {
        let before = (problem.face_springs.len(), problem.contacts.len());
        let Checked {
            condition,
            triangles,
            spot,
            place,
        } = one;
        cx.check_cancelled()?;
        let mut sides = own.sides(&shape, triangles)?;
        let is_load = matches!(
            condition,
            FaceCondition::Force { .. } | FaceCondition::ForceAt { .. } | FaceCondition::Output { .. }
        );
        if is_load {
            sides.retain(|s| !is_void(s.cell));
        }
        // The value on each unit of area. The sides measure themselves, so that a total stays exact on bent ones.
        let mut weights: Vec<(u32, f64)> = vec![];
        if let Some((_, pieces)) = spot {
            let is_left = |t: u32| !is_load || !is_void(volume.cell_of_triangle[shape.ids[t as usize] as usize]);
            own.weights(&shape, pieces.iter().filter(|(t, _)| is_left(*t)), &mut weights)?;
        } else {
            make_room(&mut weights, sides.iter().map(|s| s.count).sum())?;
            weights.extend(
                sides
                    .iter()
                    .flat_map(|s| s.nodes().iter().copied().zip(s.weights(mesh))),
            );
        }
        if is_load && weights.is_empty() {
            return bad(all_void(place));
        }
        let share = |per: &Per| match per {
            Per::Total => 1.0 / weights.iter().map(|(_, weight)| weight).sum::<f64>(),
            Per::Area => 1.0,
        };
        let spread = |to: &mut [f64], value: &[f64; 3], share: f64| {
            for (node, weight) in &weights {
                for (to, value) in to[3 * *node as usize..].iter_mut().zip(value) {
                    *to += value * share * weight;
                }
            }
        };
        match condition {
            // Nodes would hold more than the spot, or nothing where it lies between them.
            FaceCondition::Fixed { components, .. } if let Some((_, pieces)) = spot => {
                own.add_springs(&shape, pieces, held(*components), &mut problem)?;
            }
            FaceCondition::Spring { stiffness, per, .. } if let Some((_, pieces)) = spot => {
                let share = one.share(&shape, per);
                own.add_springs(&shape, pieces, stiffness.map(|k| k * share), &mut problem)?;
            }
            FaceCondition::Fixed { components, .. } => {
                for node in sides.iter().flat_map(|s| s.nodes()) {
                    for (fixed, held) in problem.fixed[3 * *node as usize..].iter_mut().zip(components) {
                        *fixed |= held;
                    }
                }
                let mut nodes = room_for(sides.iter().map(|s| s.count).sum())?;
                nodes.extend(
                    sides
                        .iter()
                        .flat_map(|s| s.nodes())
                        .map(|n| (*n, mesh.points[*n as usize], *components)),
                );
                nodes.sort_by_key(|n| n.0);
                nodes.dedup_by_key(|n| n.0);
                all_acts.set(n, On::Fixed(nodes));
            }
            FaceCondition::Spring { stiffness, per, .. } => {
                if problem.springs.is_empty() {
                    problem.springs = try_vec(0.0, 3 * nodes)?;
                }
                let share = share(per);
                spread(&mut problem.springs, stiffness, share);
                let each = |(node, weight): &(u32, f64)| {
                    let own = stiffness.map(|k| k * share * weight);
                    (*node, mesh.points[*node as usize], own)
                };
                all_acts.set(n, On::Nodes(weights.iter().map(each).collect()));
            }
            FaceCondition::Bolt { .. } => {
                let bolts = bolts.as_ref().expect("every bolt was found above");
                for (pieces, stiffness) in &bolts.bands {
                    own.add_springs(&shape, pieces, *stiffness, &mut problem)?;
                }
                for head in &bolts.heads {
                    let springs = match &head.on {
                        Seat::OnFaces(pieces) => own.springs(&shape, pieces, head.stiffness)?,
                        Seat::Sunk(sunk) => {
                            let [all, left] = [std::slice::from_ref(&sunk.pocket), &pockets]
                                .map(|emptied| own.springs_under(sunk, emptied, head.stiffness, cx));
                            let left = left?;
                            check_floor(&all?, &left, place)?;
                            left
                        }
                    };
                    add_contacts(&mut problem, springs, head.push)?;
                }
            }
            FaceCondition::Force { force, per, aim, .. } => {
                let share = share(per);
                let shares = weights.iter().map(|(node, weight)| (*node, share * weight));
                all_acts.set(n, acts::load(shares.collect(), *force));
                if let Some(aim) = *aim {
                    let (mut spread, force) = (try_vec(0.0, nodes)?, *force);
                    weights
                        .iter()
                        .for_each(|(node, weight)| spread[*node as usize] += share * weight);
                    problem.turning.push(Turning { spread, force, aim });
                } else {
                    spread(&mut problem.load, force, share);
                }
            }
            FaceCondition::ForceAt { force, at, .. } => {
                let share = share(&Per::Total);
                let shares = weights.iter().map(|(node, weight)| (*node, share * weight));
                let place_of = |node| mesh.points[node as usize];
                let on = acts::load(shares.collect(), *force).acting_at(*at, place_of, place)?;
                on.add_to(&mut problem.load);
                all_acts.set(n, on);
            }
            FaceCondition::Output { direction, .. } => {
                if problem.output.is_empty() {
                    problem.output = try_vec(0.0, 3 * nodes)?;
                }
                spread(&mut problem.output, direction, share(&Per::Total));
                all_acts.set(n, acts::load(weights.clone(), [0.0; 3]));
            }
            FaceCondition::BodyForce { force } => all_acts.weigh(n, &mut problem, *force),
            // They came first: a force needs to know what is void.
            FaceCondition::Zone { .. } | FaceCondition::ZoneIn { .. } | FaceCondition::ZoneInside { .. } => {}
            FaceCondition::Within { .. } => unreachable!("`Checked` has taken the spot off"),
        }
        all_acts.add_new_springs(n, &problem, before, |cell| own.corners(cell))?;
    }
    let sagging = check_held(&own, &shape, &conditions, &problem, cx)?;
    if let Some(message) = sagging.filter(|_| all_acts.weighs() && !is_result) {
        all_acts.refuse_loose(&problem, message)?;
    }
    if let Some(folded) = folded {
        let mut before = room_for(problem.fixed.len())?;
        before.extend_from_slice(&problem.fixed);
        folded.join_fixed(&mut problem.fixed)?;
        all_acts.hold_more(&before, &problem.fixed, &mesh.points)?;
        all_acts = all_acts.unfolded(folded, |cell| own.corners(cell))?;
    }
    Ok((problem, all_acts))
}

/// Refuses a force or an output on a body that nothing holds, and returns why a weight is to be refused. Only cells with a common
/// side belong to one body: at an edge or a node they would turn like at a hinge.
fn check_held(
    own: &OwnMesh<'_>,
    shape: &Shape,
    conditions: &[Checked<'_>],
    problem: &Problem,
    cx: &Context<'_>,
) -> Result<Option<String>, JobError> {
    let kinds = &own.volume.mesh.kinds;
    // Sorted, the two at the same place are neighbors.
    let mut all: Vec<([u32; 4], u32)> = room_for(kinds.iter().map(|k| sides(*k).len()).sum())?;
    for (cell, kind) in kinds.iter().enumerate() {
        if cell % CHUNK == 0 {
            cx.check_cancelled()?;
        }
        let nodes = own.cell(cell);
        all.extend(sides(*kind).iter().map(|s| (key(&side_of(nodes, s)), cell as u32)));
    }
    cx.check_cancelled()?;
    all.sort_unstable();
    cx.check_cancelled()?;
    let mut body = numbered(kinds.len())?;
    for pair in all.windows(2).filter(|pair| pair[0].0 == pair[1].0) {
        join(&mut body, pair[0].1, pair[1].1);
    }
    drop(all);
    // The smallest number of a body stands for it, so those before `cell` are done.
    let mut held = try_vec([false; 3], body.len())?;
    for cell in 0..body.len() {
        body[cell] = body[body[cell] as usize];
        for node in own.cell(cell) {
            for (c, held) in held[body[cell] as usize].iter_mut().enumerate() {
                let i = 3 * *node as usize + c;
                *held |= problem.fixed[i] || problem.springs.get(i).is_some_and(|k| *k > 0.0);
            }
        }
    }
    let contacts = problem.contacts.iter().map(|c| &c.spring);
    for FaceSpring { cell, stiffness, .. } in problem.face_springs.iter().chain(contacts) {
        for (held, k) in held[body[*cell] as usize].iter_mut().zip(stiffness) {
            *held |= *k > 0.0;
        }
    }
    for one in conditions {
        if one.condition.load(false).or(one.condition.load(true)).is_none() {
            continue;
        }
        for side in own.sides(shape, &one.reached())? {
            let held = held[body[side.cell as usize] as usize];
            if let Some(axis) = held.iter().position(|h| !h) {
                return bad(format!(
                    "{} acts on a body that nothing holds in the {} direction: add a support to it",
                    one.place,
                    ["x", "y", "z"][axis]
                ));
            }
        }
    }
    let free = (0..body.len())
        .filter(|cell| body[*cell] as usize == *cell)
        .find_map(|cell| held[cell].iter().position(|h| !h));
    Ok(free.map(|axis| sags(["x", "y", "z"][axis])))
}

pub struct OwnMesh<'a> {
    surface: &'a Surface,
    volume: &'a Volume,
    /// Where the nodes of each cell begin.
    pub start: Vec<u32>,
}

struct Side {
    /// Counterclockwise as seen from outside. The last of a triangle is its first again.
    corners: [u32; 4],
    count: usize,
    cell: u32,
}

impl<'a> OwnMesh<'a> {
    pub fn new(surface: &'a Surface, volume: &'a Volume) -> Result<Self, JobError> {
        let Volume {
            mesh,
            node_of_point,
            cell_of_triangle,
            ..
        } = volume;
        // Refuses cells whose nodes do not exist.
        topo_core::mesh::used(mesh)?;
        let sound = node_of_point.len() == surface.points.len()
            && node_of_point.iter().all(|n| (*n as usize) < mesh.points.len())
            && cell_of_triangle.len() == surface.triangles.len()
            && cell_of_triangle.iter().all(|c| (*c as usize) < mesh.kinds.len())
            && surface
                .triangles
                .as_flattened()
                .iter()
                .all(|p| (*p as usize) < node_of_point.len());
        if !sound {
            return bad("the surface does not belong to the mesh");
        }
        Ok(Self {
            surface,
            volume,
            start: starts(&mesh.kinds)?,
        })
    }

    pub fn cell(&self, cell: usize) -> &[u32] {
        nodes_of(&self.volume.mesh.nodes, &self.start, cell)
    }

    /// Nodes and places as [`Acts::add_springs`] takes them, and the edge of a cube as large as the cell
    fn corners(&self, cell: usize) -> ([u32; 8], [Vec3; 8], f64) {
        let (mesh, own) = (&self.volume.mesh, self.cell(cell));
        let nodes: [u32; 8] = std::array::from_fn(|c| *own.get(c).unwrap_or(&own[0]));
        let (volume, _) = measure(mesh.kinds[cell], own, &mesh.points);
        let places = nodes.map(|n| mesh.points[n as usize]);
        (nodes, places, math::pow(volume, 1.0 / 3.0))
    }

    pub fn center(&self, cell: usize) -> Vec3 {
        let nodes = self.cell(cell);
        let sum = nodes
            .iter()
            .fold([0.0; 3], |sum, n| add(sum, self.volume.mesh.points[*n as usize]));
        scale(sum, 1.0 / nodes.len() as f64)
    }

    pub fn triangle(&self, t: usize) -> [u32; 3] {
        self.surface.triangles[t].map(|p| self.volume.node_of_point[p as usize])
    }

    fn add_zone(&self, shape: &Shape, one: &Checked<'_>, zones: &mut [Zone], cx: &Context<'_>) -> Result<(), JobError> {
        let mut each = |zone: Zone, has: &dyn Fn(usize) -> bool| -> Result<bool, JobError> {
            let mut reached = false;
            for (cell, own_zone) in zones.iter_mut().enumerate() {
                if cell % CHUNK == 0 {
                    cx.check_cancelled()?;
                }
                if has(cell) {
                    *own_zone = zone;
                    reached = true;
                }
            }
            Ok(reached)
        };
        match one.condition {
            FaceCondition::ZoneIn { body, zone } => {
                if !each(*zone, &|cell| body.has(self.center(cell)))? {
                    return bad(reaches_nothing(&one.place));
                }
            }
            FaceCondition::ZoneInside { surface, zone } => {
                let body = Enclosed::new(surface, &one.place, cx)?;
                if !each(*zone, &|cell| body.has(self.center(cell)))? {
                    return bad(reaches_nothing(&one.place));
                }
            }
            FaceCondition::Zone {
                depth, straight, zone, ..
            } => {
                let mut touched = try_vec(false, self.volume.mesh.points.len())?;
                let mut behind = try_vec(false, self.volume.mesh.kinds.len())?;
                if one.spot.is_some() || *straight {
                    for t in one.reached() {
                        behind[self.volume.cell_of_triangle[shape.ids[t as usize] as usize] as usize] = true;
                    }
                } else {
                    for node in self.sides(shape, &one.triangles)?.iter().flat_map(|s| s.nodes()) {
                        touched[*node as usize] = true;
                    }
                }
                let corners = |n: u32| one.piece(shape, n);
                let reach = Reach::new(one.count(), &corners, *depth, *straight, [0.0; 3], cx)?;
                each(*zone, &|cell| {
                    behind[cell] || self.cell(cell).iter().any(|n| touched[*n as usize]) || reach.has(self.center(cell))
                })?;
            }
            _ => {}
        }
        Ok(())
    }

    fn add_springs(
        &self,
        shape: &Shape,
        pieces: &[(u32, [Vec3; 3])],
        stiffness: [f64; 3],
        problem: &mut Problem,
    ) -> Result<(), JobError> {
        let springs = self.springs(shape, pieces, stiffness)?;
        make_room(&mut problem.face_springs, springs.len())?;
        problem.face_springs.extend(springs);
        Ok(())
    }

    /// The shape function of each corner of a triangle at the corners of a piece of it, linear over the triangle.
    fn values(&self, t: usize, piece: &[Vec3; 3]) -> [[f64; 3]; 3] {
        let corners = self.surface.triangles[t].map(|p| self.surface.points[p as usize]);
        let normal = cross(sub(corners[1], corners[0]), sub(corners[2], corners[0]));
        std::array::from_fn(|i| {
            let [a, b] = [corners[(i + 1) % 3], corners[(i + 2) % 3]];
            piece.map(|p| dot(cross(sub(b, a), sub(p, a)), normal) / dot(normal, normal))
        })
    }

    /// The integral of the shape functions over the pieces, by node.
    fn weights<'p>(
        &self,
        shape: &Shape,
        pieces: impl Iterator<Item = &'p (u32, [Vec3; 3])> + Clone,
        weights: &mut Vec<(u32, f64)>,
    ) -> Result<(), JobError> {
        make_room(weights, 3 * pieces.clone().count())?;
        for (t, piece) in pieces {
            let t = shape.ids[*t as usize] as usize;
            let area = area([*piece].into_iter());
            let values = self.values(t, piece);
            let each = |v: [f64; 3]| area / 3.0 * v.iter().sum::<f64>();
            weights.extend(self.triangle(t).into_iter().zip(values.map(each)));
        }
        Ok(())
    }

    /// One spring for each triangle that has pieces, on the cell behind it. The pieces of a triangle follow one
    /// another. On a side with four corners the displacement is taken as linear over each of its two triangles.
    fn springs(
        &self,
        shape: &Shape,
        pieces: &[(u32, [Vec3; 3])],
        stiffness: [f64; 3],
    ) -> Result<Vec<FaceSpring>, JobError> {
        let mut springs = room_for(pieces.len())?;
        for pieces in pieces.chunk_by(|a, b| a.0 == b.0) {
            let t = shape.ids[pieces[0].0 as usize] as usize;
            let cell = self.volume.cell_of_triangle[t] as usize;
            let nodes = self.triangle(t);
            let mut place = [0; 3];
            for (place, node) in place.iter_mut().zip(nodes) {
                match self.cell(cell).iter().position(|n| *n == node) {
                    Some(at) => *place = at,
                    None => return bad("the surface does not belong to the mesh"),
                }
            }
            let mut full = [[0.0; 8]; 8];
            for (_, piece) in pieces {
                let area = area([*piece].into_iter());
                // They are linear, so this integral is exact.
                let values = self.values(t, piece);
                for (i, a) in values.iter().enumerate() {
                    for (j, b) in values.iter().enumerate() {
                        let each: f64 = a.iter().zip(b).map(|(a, b)| a * b).sum();
                        let all = a.iter().sum::<f64>() * b.iter().sum::<f64>();
                        full[place[i]][place[j]] += area / 12.0 * (each + all);
                    }
                }
            }
            let spring = FaceSpring {
                cell,
                shape: PAIRS.map(|(i, j)| full[i][j]),
                stiffness,
            };
            if spring.shape.iter().any(|x| *x > 0.0) {
                springs.push(spring);
            }
        }
        Ok(springs)
    }

    /// One spring for each cell behind the floor of a pocket that is not `emptied`, over its sides to cells of the pocket.
    fn springs_under(
        &self,
        sunk: &Sunk,
        emptied: &[Body],
        stiffness: [f64; 3],
        cx: &Context<'_>,
    ) -> Result<Vec<FaceSpring>, JobError> {
        let kinds = &self.volume.mesh.kinds;
        let is_taken = |cell: usize| sunk.pocket.has(self.center(cell));
        let mut open = BTreeSet::new();
        for (cell, kind) in kinds.iter().enumerate() {
            if cell % CHUNK == 0 {
                cx.check_cancelled()?;
            }
            if is_taken(cell) {
                let nodes = self.cell(cell);
                open.extend(sides(*kind).iter().map(|s| key(&side_of(nodes, s))));
            }
        }
        let mut springs = vec![];
        for (cell, kind) in kinds.iter().enumerate() {
            if cell % CHUNK == 0 {
                cx.check_cancelled()?;
            }
            let nodes = self.cell(cell);
            if open.is_empty()
                || sunk.is_beyond(self.center(cell)[sunk.axis])
                || emptied.iter().any(|e| e.has(self.center(cell)))
            {
                continue;
            }
            // By the corners of the cell
            let mut weights = [0.0; 8];
            for corners in sides(*kind).iter().filter(|s| open.contains(&key(&side_of(nodes, s)))) {
                let side = Side {
                    corners: std::array::from_fn(|i| nodes[corners[i % corners.len()]]),
                    count: corners.len(),
                    cell: cell as u32,
                };
                // Only what of it lies across the axis carries the head.
                let along = side.across(&self.volume.mesh)[sunk.axis] * if sunk.is_up() { 1.0 } else { -1.0 };
                if along > 0.0 {
                    for (corner, weight) in corners.iter().zip(side.weights(&self.volume.mesh)) {
                        weights[*corner] += along * weight;
                    }
                }
            }
            if weights.iter().any(|w| *w > 0.0) {
                let shape = PAIRS.map(|(i, j)| if i == j { weights[i] } else { 0.0 });
                push(&mut springs, FaceSpring { cell, shape, stiffness })?;
            }
        }
        Ok(springs)
    }

    /// The sides that have one of these triangles of the shape, each once, in the order of the mesh.
    fn sides(&self, shape: &Shape, triangles: &[u32]) -> Result<Vec<Side>, JobError> {
        let mut found: Vec<(u32, usize)> = room_for(triangles.len())?;
        for t in triangles {
            let t = shape.ids[*t as usize] as usize;
            let (corners, cell) = (self.triangle(t), self.volume.cell_of_triangle[t]);
            let nodes = self.cell(cell as usize);
            let has = |side: &&[usize]| corners.iter().all(|n| side.iter().any(|c| nodes[*c] == *n));
            match sides(self.volume.mesh.kinds[cell as usize]).iter().position(has) {
                Some(side) => found.push((cell, side)),
                None => return bad("the surface does not belong to the mesh"),
            }
        }
        found.sort_unstable();
        found.dedup();
        let mut all = room_for(found.len())?;
        all.extend(found.iter().map(|(cell, side)| {
            let corners = sides(self.volume.mesh.kinds[*cell as usize])[*side];
            let nodes = self.cell(*cell as usize);
            Side {
                corners: std::array::from_fn(|i| nodes[corners[i % corners.len()]]),
                count: corners.len(),
                cell: *cell,
            }
        }));
        Ok(all)
    }
}

/// Where the nodes of each cell begin, and at the end their number.
pub fn starts(kinds: &[CellKind]) -> Result<Vec<u32>, JobError> {
    let mut start = try_vec(0, kinds.len() + 1)?;
    for (cell, kind) in kinds.iter().enumerate() {
        start[cell + 1] = start[cell] + kind.nodes() as u32;
    }
    Ok(start)
}

pub fn nodes_of<'a>(nodes: &'a [u32], start: &[u32], cell: usize) -> &'a [u32] {
    &nodes[start[cell] as usize..start[cell + 1] as usize]
}

impl Side {
    fn nodes(&self) -> &[u32] {
        &self.corners[..self.count]
    }

    /// Its mean direction out of the cell, of length 1 or shorter
    fn across(&self, mesh: &Mesh) -> Vec3 {
        let p = self.corners.map(|n| mesh.points[n as usize]);
        // For a triangle the last corner is the first again.
        let twice = if self.count == 3 {
            cross(sub(p[1], p[0]), sub(p[2], p[0]))
        } else {
            cross(sub(p[2], p[0]), sub(p[3], p[1]))
        };
        scale(twice, 1.0 / length(twice))
    }

    /// The integral of the shape function of each node over the side; for a triangle the last is no node's. Four Gauss
    /// points on a quadrilateral, whose size may change from place to place.
    fn weights(&self, mesh: &Mesh) -> [f64; 4] {
        let p = self.corners.map(|n| mesh.points[n as usize]);
        if self.count == 3 {
            let third = length(cross(sub(p[1], p[0]), sub(p[2], p[0]))) / 6.0;
            return [third, third, third, 0.0];
        }
        let half = 0.5 / 3f64.sqrt();
        let gauss = [0.5 - half, 0.5 + half];
        let mut weights = [0.0; 4];
        for (u, v) in gauss.iter().flat_map(|u| gauss.map(|v| (*u, v))) {
            let mix = |a: Vec3, b: Vec3, t: f64| add(scale(a, 1.0 - t), scale(b, t));
            let along = mix(sub(p[1], p[0]), sub(p[2], p[3]), v);
            let across = mix(sub(p[3], p[0]), sub(p[2], p[1]), u);
            let size = 0.25 * length(cross(along, across));
            let values = [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v];
            weights.iter_mut().zip(values).for_each(|(w, n)| *w += size * n);
        }
        weights
    }
}
