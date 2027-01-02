//! The share of a free mesh that is enough where the mesh falls onto itself, and the way back to the whole.

use super::sorted::{NONE, used};
use crate::discretization::Mesh;
use crate::job::{Context, JobError, room_for, try_collect, try_vec};
use crate::problem::{Contact, FaceSpring, Problem, Zone};
use crate::symmetry::{Image, Images, Loads, Mirrored, Turn, of_load};

/// Two nodes closer than this share of the diagonal are the same: files may have been written with few digits.
const SAME: f64 = 1e-4;

/// A place on none of the planes that there are. The computed share is the one on its side of all planes.
const SIDE: [f64; 3] = [-1.0, -0.6, -0.3];

/// Nodes and cells keep their order.
#[derive(Clone)]
pub struct Folded {
    pub mesh: Mesh,
    /// How often the whole has what is computed.
    copies: usize,
    /// For each node of the whole the computed one, and which of `images` lays that onto it. [`NONE`] without a cell.
    nodes: Vec<(u32, u8)>,
    /// For each load, or once for all of them
    images: Vec<Vec<Image>>,
    /// For each cell of the whole the computed one, and which of `images` lays that onto it.
    cells: Vec<(u32, u8)>,
    /// The number in the whole of each computed cell.
    kept: Vec<u32>,
    /// For each computed cell the first one that must have the same density; empty if no two of them must.
    pub orbits: Vec<u32>,
    planes: Vec<OnPlane>,
}

/// A node on one or several planes that the computed share ends at
#[derive(Clone)]
struct OnPlane {
    node: u32,
    /// Those of the images that leave it where it is
    images: Vec<u8>,
}

/// What a turn makes of the numbers of the nodes and cells.
struct Moved {
    nodes: Vec<u32>,
    cells: Vec<u32>,
}

/// The mesh with its nodes in boxes, to find those at a place.
struct Places<'a> {
    mesh: &'a Mesh,
    used: Vec<bool>,
    middle: [f64; 3],
    near: f64,
    /// Sorted
    boxes: Vec<([i64; 3], u32)>,
    /// The sorted nodes of each cell, with 0 to 4 times [`NONE`] at the end, sorted
    cells: Vec<([u32; 8], u32)>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The normal of the plane that a turn mirrors across, on the side away from [`SIDE`]; `None` for any other turn.
fn normal(turn: Turn) -> Option<[f64; 3]> {
    if !turn.is_mirror() {
        return None;
    }
    let image = turn.vector(SIDE);
    let across: [f64; 3] = std::array::from_fn(|d| image[d] - SIDE[d]);
    let length = dot(across, across).sqrt();
    Some(across.map(|x| x / length))
}

impl<'a> Places<'a> {
    fn new(mesh: &'a Mesh) -> Result<Self, JobError> {
        let used = used(mesh)?;
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (p, _) in mesh.points.iter().zip(&used).filter(|(_, used)| **used) {
            for d in 0..3 {
                (low[d], high[d]) = (low[d].min(p[d]), high[d].max(p[d]));
            }
        }
        let extent: [f64; 3] = std::array::from_fn(|d| high[d] - low[d]);
        let near = SAME * dot(extent, extent).sqrt();
        if !(near > 0.0 && near.is_finite()) {
            return Err(JobError::BadInput("the mesh has no size".into()));
        }
        let mut places = Self {
            mesh,
            middle: std::array::from_fn(|d| 0.5 * (low[d] + high[d])),
            near,
            boxes: try_vec(([0; 3], 0), used.iter().filter(|u| **u).count())?,
            cells: try_vec(([NONE; 8], 0), mesh.kinds.len())?,
            used,
        };
        let mut boxes = std::mem::take(&mut places.boxes);
        let nodes = (0..places.used.len()).filter(|n| places.used[*n]);
        for (to, node) in boxes.iter_mut().zip(nodes) {
            *to = (places.of(places.off_middle(node), 0.0), node as u32);
        }
        boxes.sort_unstable();
        places.boxes = boxes;
        let mut nodes = &mesh.nodes[..];
        for (cell, (to, kind)) in places.cells.iter_mut().zip(&mesh.kinds).enumerate() {
            let own;
            (own, nodes) = nodes.split_at(kind.nodes());
            to.0[..own.len()].copy_from_slice(own);
            to.0.sort_unstable();
            to.1 = cell as u32;
        }
        places.cells.sort_unstable();
        Ok(places)
    }

    fn off_middle(&self, node: usize) -> [f64; 3] {
        std::array::from_fn(|d| self.mesh.points[node][d] - self.middle[d])
    }

    /// Boxes are twice as wide as two places may be apart, so what is near lies in one of two along each axis.
    fn of(&self, p: [f64; 3], shift: f64) -> [i64; 3] {
        p.map(|x| ((x + shift) / (2.0 * self.near)).floor() as i64)
    }

    fn node_at(&self, p: [f64; 3]) -> Option<u32> {
        let ends = [self.of(p, -self.near), self.of(p, self.near)];
        let mut best = (self.near, None);
        for corner in 0..8 {
            if (0..3).any(|d| corner >> d & 1 == 1 && ends[0][d] == ends[1][d]) {
                continue;
            }
            let at = [0, 1, 2].map(|d| ends[corner >> d & 1][d]);
            let first = self.boxes.partition_point(|b| b.0 < at);
            for (_, node) in self.boxes[first..].iter().take_while(|b| b.0 == at) {
                let own = self.off_middle(*node as usize);
                let off: [f64; 3] = std::array::from_fn(|d| own[d] - p[d]);
                let off = dot(off, off).sqrt();
                if off < best.0 {
                    best = (off, Some(*node));
                }
            }
        }
        best.1
    }

    /// `None` if the mesh does not fall onto itself.
    fn moved(&self, turn: Turn, cx: &Context<'_>) -> Result<Option<Moved>, JobError> {
        const EACH: usize = 1 << 14;
        let mut nodes = try_vec(NONE, self.used.len())?;
        let mut met = try_vec(false, self.used.len())?;
        for node in (0..self.used.len()).filter(|n| self.used[*n]) {
            if node % EACH == 0 {
                cx.check_cancelled()?;
            }
            match self.node_at(turn.vector(self.off_middle(node))) {
                Some(image) if !std::mem::replace(&mut met[image as usize], true) => nodes[node] = image,
                _ => return Ok(None),
            }
        }
        let mut cells = try_vec(NONE, self.cells.len())?;
        for (n, (own, cell)) in self.cells.iter().enumerate() {
            if n % EACH == 0 {
                cx.check_cancelled()?;
            }
            let mut image = own.map(|n| if n == NONE { NONE } else { nodes[n as usize] });
            image.sort_unstable();
            match self.cells.binary_search_by_key(&image, |c| c.0) {
                Ok(there) => cells[*cell as usize] = self.cells[there].1,
                Err(_) => return Ok(None),
            }
        }
        Ok(Some(Moved { nodes, cells }))
    }

    /// Whether no cell has nodes on both sides of the plane.
    fn divided_by(&self, normal: [f64; 3]) -> bool {
        self.cells.iter().all(|(nodes, _)| {
            let own = nodes.iter().filter(|n| **n != NONE);
            let off = own.map(|n| dot(self.off_middle(*n as usize), normal));
            let (low, high) = off.fold((0.0, 0.0), |(l, h): (f64, f64), x| (l.min(x), h.max(x)));
            low > -self.near || high < self.near
        })
    }
}

/// What a mesh makes of a turn
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Match {
    /// The mesh does not fall onto itself.
    No,
    /// It does, but no share of it is enough: the plane goes through cells, or the turn is no mirroring.
    Whole,
    /// It does, and the plane lies between cells.
    Divided,
}

pub fn turns_of(mesh: &Mesh, turns: &[Turn], cx: &Context<'_>) -> Result<Vec<Match>, JobError> {
    let places = Places::new(mesh)?;
    let mut all = vec![];
    for turn in turns {
        all.push(if places.moved(*turn, cx)?.is_none() {
            Match::No
        } else if normal(*turn).is_some_and(|normal| places.divided_by(normal)) {
            Match::Divided
        } else {
            Match::Whole
        });
    }
    Ok(all)
}

impl Folded {
    /// The design is to look the same after all `chosen` turns, which the mesh has to fall onto itself after. Of the
    /// mirrorings whose [`Loads`](crate::symmetry::Loads) are given, one share is computed.
    pub fn new(mesh: &Mesh, chosen: &[Image], cx: &Context<'_>) -> Result<Self, JobError> {
        Self::by_load(mesh, &[chosen.to_vec()], cx)
    }

    /// [`Folded::new`] where the same turns make something else of each of several loads: `all` has an entry for each load,
    /// or one for all of them, with the same turns in the same order. Where the loads of one are given, all have to be.
    pub fn by_load(mesh: &Mesh, all: &[Vec<Image>], cx: &Context<'_>) -> Result<Self, JobError> {
        let bad = |why: &str| Err(JobError::BadInput(why.into()));
        let Some(chosen) = all.first() else {
            return bad("a mesh is folded for one load at least");
        };
        let places = Places::new(mesh)?;
        let mut moved = vec![];
        for image in chosen {
            match places.moved(image.turn, cx)? {
                Some(there) => moved.push(there),
                None => return bad("the mesh does not have the symmetry that was chosen for its design"),
            }
        }
        // Those that take a share only, with what they make of the numbers
        let folding: Vec<(Image, &Moved)> = chosen
            .iter()
            .zip(&moved)
            .filter(|(i, _)| i.loads.is_some() && normal(i.turn).is_some_and(|n| places.divided_by(n)))
            .map(|(image, moved)| (*image, moved))
            .collect();
        let images = Image::all(&folding.iter().map(|f| f.0).collect::<Vec<_>>());
        // In the same order for every load, as only the turns decide on it
        let is_folding = |image: &&Image| folding.iter().any(|(own, _)| own.turn == image.turn);
        let under = |own: &Vec<Image>| Image::all(&own.iter().filter(is_folding).copied().collect::<Vec<_>>());
        let by_load: Vec<Vec<Image>> = all.iter().map(under).collect();
        let normals: Vec<[f64; 3]> = images.iter().filter_map(|i| normal(i.turn)).collect();

        let mut cells = try_vec((NONE, 0), mesh.kinds.len())?;
        let (mut kept, mut nodes, mut own) = (vec![], try_vec((NONE, 0), mesh.points.len())?, Mesh::default());
        let mut rest = &mesh.nodes[..];
        for (cell, kind) in mesh.kinds.iter().enumerate() {
            let corners;
            (corners, rest) = rest.split_at(kind.nodes());
            let mut center = [0.0; 3];
            for node in corners {
                let p = places.off_middle(*node as usize);
                (0..3).for_each(|d| center[d] += p[d]);
            }
            if normals.iter().all(|n| dot(*n, center) < 0.0) {
                cells[cell].0 = kept.len() as u32;
                kept.push(cell as u32);
                own.kinds.push(*kind);
                own.nodes.extend(corners);
                corners.iter().for_each(|n| nodes[*n as usize].0 = 0);
            }
        }
        for (node, (number, _)) in nodes.iter_mut().enumerate().filter(|(_, n)| n.0 != NONE) {
            *number = own.points.len() as u32;
            own.points.push(mesh.points[node]);
        }
        own.nodes.iter_mut().for_each(|n| *n = nodes[*n as usize].0);

        let after = |image: u8, by: Image| {
            let image = images[image as usize].then(by);
            images.iter().position(|i| i.turn == image.turn).unwrap_or(0) as u8
        };
        // From the computed share on, image after image
        let mut found: Vec<u32> = (0..nodes.len() as u32)
            .filter(|n| nodes[*n as usize].0 != NONE)
            .collect();
        let mut next = 0;
        while next < found.len() {
            let from = found[next] as usize;
            let (number, image) = nodes[from];
            for (by, moved) in &folding {
                let to = moved.nodes[from] as usize;
                if nodes[to].0 == NONE {
                    nodes[to] = (number, after(image, *by));
                    found.push(to as u32);
                }
            }
            next += 1;
        }
        let mut found = kept.clone();
        let mut next = 0;
        while next < found.len() {
            let from = found[next] as usize;
            let (number, image) = cells[from];
            for (by, moved) in &folding {
                let to = moved.cells[from] as usize;
                if cells[to].0 == NONE {
                    cells[to] = (number, after(image, *by));
                    found.push(to as u32);
                }
            }
            next += 1;
        }
        if cells.iter().any(|c| c.0 == NONE) || cells.len() != kept.len() * images.len() {
            return bad("the mesh does not consist of equal shares on both sides of its planes");
        }

        let mut planes = vec![];
        for (node, p) in own.points.iter().enumerate() {
            let p: [f64; 3] = std::array::from_fn(|d| p[d] - places.middle[d]);
            let on = |image: &Image| {
                let there = image.turn.vector(p);
                let off: [f64; 3] = std::array::from_fn(|d| there[d] - p[d]);
                // Mirrored, it is twice as far away as the plane.
                dot(off, off).sqrt() < 2.0 * places.near
            };
            let all: Vec<u8> = (0..images.len() as u8).filter(|i| on(&images[*i as usize])).collect();
            if all.len() > 1 {
                planes.push(OnPlane {
                    node: node as u32,
                    images: all,
                });
            }
        }
        let mut orbits: Vec<u32> = (0..kept.len() as u32).collect();
        for moved in &moved {
            for (cell, to) in moved.cells.iter().enumerate() {
                join(&mut orbits, cells[cell].0, cells[*to as usize].0);
            }
        }
        for cell in 0..orbits.len() {
            orbits[cell] = orbits[orbits[cell] as usize];
        }
        if orbits.iter().enumerate().all(|(cell, first)| cell as u32 == *first) {
            orbits.clear();
        }
        Ok(Self {
            mesh: own,
            copies: images.len(),
            nodes,
            images: by_load,
            cells,
            kept,
            orbits,
            planes,
        })
    }

    pub fn copies(&self) -> usize {
        self.copies
    }

    /// The nodes on the planes, for each load or once for all of them. With `turning` forces of uncertain direction: for the load as entered,
    /// then for a force along x, y and z.
    pub(crate) fn planes(&self, turning: bool) -> Result<Vec<Vec<Images>>, JobError> {
        let under = |images: &Vec<Image>| {
            let of = |plane: &OnPlane| Images {
                node: plane.node,
                all: plane.images.iter().map(|i| images[*i as usize]).collect(),
            };
            try_collect(self.planes.iter().map(of))
        };
        let mut all: Vec<Vec<Images>> = self.images.iter().map(under).collect::<Result<_, _>>()?;
        if turning && self.copies > 1 {
            for axis in 0..3 {
                all.push(self.planes_as(|turn| Loads::along(axis, turn))?);
            }
        }
        Ok(all)
    }

    /// The nodes on the planes for something else of which each image is kept or reversed like this
    fn planes_as(&self, loads: impl Fn(Turn) -> Loads) -> Result<Vec<Images>, JobError> {
        let of = |plane: &OnPlane| Images {
            node: plane.node,
            all: plane
                .images
                .iter()
                .map(|i| {
                    let turn = self.turn(*i);
                    Image {
                        turn,
                        loads: Some(loads(turn)),
                    }
                })
                .collect(),
        };
        try_collect(self.planes.iter().map(of))
    }

    /// As [`Folded::planes`], for a movement of this kind
    pub(crate) fn planes_of_kind(&self, kind: &Mirrored) -> Result<Vec<Images>, JobError> {
        self.planes_as(|turn| turn.under(kind))
    }

    /// Along the axes normal to its planes, what becomes of the first load
    pub(crate) fn mirrored(&self) -> Mirrored {
        let of = |axis| self.images[0].iter().find(|image| image.turn == Turn::mirror(axis));
        [0, 1, 2].map(|axis| of(axis)?.loads)
    }

    /// The computed node that stands for this one of the whole, and what lays it there
    pub(crate) fn image_of(&self, node: u32) -> (u32, Turn) {
        let (own, image) = self.nodes[node as usize];
        (own, self.turn(image))
    }

    /// What it makes of a place or of values that do not depend on a load
    fn turn(&self, image: u8) -> Turn {
        self.images[0][image as usize].turn
    }

    /// A zone counts for all its images, solid before void.
    pub fn join_zones(&self, zones: &mut [Zone]) -> Result<(), JobError> {
        let joined = self.joined(zones)?;
        for ((cell, _), zone) in self.cells.iter().zip(zones) {
            *zone = joined[*cell as usize];
        }
        Ok(())
    }

    /// What one of the images of a node holds, all of them do.
    pub fn join_fixed(&self, fixed: &mut [bool]) -> Result<(), JobError> {
        let either = |a: [bool; 3], b: [bool; 3]| std::array::from_fn(|c| a[c] || b[c]);
        let mut joined = try_vec([false; 3], self.mesh.points.len())?;
        let fixed = fixed.as_chunks_mut::<3>().0;
        for (held, (node, image)) in fixed.iter().zip(&self.nodes).filter(|(_, n)| n.0 != NONE) {
            let back = self.turn(*image).back();
            joined[*node as usize] = either(joined[*node as usize], back.along_axes(*held));
        }
        for OnPlane { node, images } in &self.planes {
            let own = joined[*node as usize];
            let all = images.iter().map(|i| self.turn(*i).along_axes(own));
            joined[*node as usize] = all.fold(own, either);
        }
        for (held, (node, image)) in fixed.iter_mut().zip(&self.nodes).filter(|(_, n)| n.0 != NONE) {
            *held = self.turn(*image).along_axes(joined[*node as usize]);
        }
        Ok(())
    }

    /// The zones of the computed cells
    fn joined(&self, zones: &[Zone]) -> Result<Vec<Zone>, JobError> {
        let first = |cell: u32| *self.orbits.get(cell as usize).unwrap_or(&cell) as usize;
        let mut joined = try_vec(Zone::Free, self.kept.len())?;
        for ((cell, _), zone) in self.cells.iter().zip(zones) {
            let all = &mut joined[first(*cell)];
            if *all != Zone::Solid && *zone != Zone::Free {
                *all = *zone;
            }
        }
        for cell in 0..joined.len() {
            joined[cell] = joined[first(cell as u32)];
        }
        Ok(joined)
    }

    /// Three values for each node of the whole, laid back onto the computed share. A node on a plane has fewer images, so its share is smaller.
    fn mean(&self, values: &[f64], back: impl Fn(u8, [f64; 3]) -> [f64; 3]) -> Result<Vec<f64>, JobError> {
        let mut sums = try_vec([0.0; 3], self.mesh.points.len())?;
        for (value, (node, image)) in values.as_chunks::<3>().0.iter().zip(&self.nodes) {
            if *node != NONE {
                let value = back(*image, *value);
                let sum: &mut [f64; 3] = &mut sums[*node as usize];
                (0..3).for_each(|c| sum[c] += value[c] / self.copies as f64);
            }
        }
        Ok(sums.into_flattened())
    }

    /// Forces at the nodes of the whole as those on the computed share, under the load with this number
    pub fn fold(&self, forces: &[f64], load: usize) -> Result<Vec<f64>, JobError> {
        let images = of_load(&self.images, load);
        self.mean(forces, |image, f| images[image as usize].back().vector(f))
    }

    /// Of the whole to that of the computed share. What the shares have in common only nearly becomes their mean.
    pub(crate) fn reduce(&self, problem: &mut Problem) -> Result<(), JobError> {
        // Across two planes that are not at right angles a movement need not be kept or reversed.
        let needs_axes = !problem.turning.is_empty() || problem.swinging.is_some();
        if needs_axes && !self.images[0].iter().all(|image| image.turn.keeps_axes()) {
            return Err(JobError::BadInput(
                "with forces of uncertain direction or a natural frequency only planes normal to an axis divide a mesh"
                    .into(),
            ));
        }
        problem.zones = self.joined(&problem.zones)?;
        if let Some(swinging) = &mut problem.swinging {
            let all = swinging.carried.iter_mut().flat_map(|one| &mut one.shares);
            all.for_each(|(node, _)| *node = self.computed_node(*node));
        }

        let nodes = self.mesh.points.len();
        let mut all = room_for(problem.load.len())?;
        for (n, load) in problem.load.chunks_exact(3 * self.nodes.len()).enumerate() {
            all.extend(self.fold(load, n)?);
        }
        problem.load = all;
        if !problem.output.is_empty() {
            problem.output = self.fold(&problem.output, 0)?;
        }
        // One that acts with every load goes on as all of them do.
        for (n, force) in problem.body_force.iter_mut().enumerate() {
            let images = of_load(&self.images, n);
            let turned = images.iter().map(|image| image.vector(*force));
            let sum = turned.fold([0.0; 3], |sum, f| std::array::from_fn(|c| sum[c] + f[c]));
            *force = sum.map(|f| f / images.len() as f64);
        }
        if !problem.springs.is_empty() {
            problem.springs = self.mean(&problem.springs, |image, k| self.turn(image).back().along_axes(k))?;
        }
        let mut fixed = try_vec([false; 3], nodes)?;
        for (own, (node, image)) in problem.fixed.as_chunks::<3>().0.iter().zip(&self.nodes) {
            if *node != NONE && self.turn(*image) == Turn::SAME {
                fixed[*node as usize] = *own;
            }
        }
        problem.fixed = fixed.into_flattened();
        if !problem.spared.is_empty() {
            let mut spared = try_vec(false, nodes)?;
            for (own, (node, _)) in problem.spared.iter().zip(&self.nodes).filter(|(_, n)| n.0 != NONE) {
                spared[*node as usize] |= *own;
            }
            problem.spared = spared;
        }
        for turning in &mut problem.turning {
            let mut spread = try_vec(0.0, nodes)?;
            for (own, (node, _)) in turning.spread.iter().zip(&self.nodes).filter(|(_, n)| n.0 != NONE) {
                spread[*node as usize] += own / self.copies as f64;
            }
            turning.spread = spread;
        }
        let keep = |spring: &mut FaceSpring| {
            let (own, _) = self.cells[spring.cell];
            let kept = self.kept[own as usize] as usize == spring.cell;
            spring.cell = own as usize;
            kept
        };
        problem.face_springs.retain_mut(keep);
        problem.contacts.retain_mut(|Contact { spring, .. }| keep(spring));
        Ok(())
    }

    /// The computed cell that stands for this one of the whole, and whether it is that itself.
    pub fn computed_cell(&self, cell: usize) -> (usize, bool) {
        let own = self.cells[cell].0 as usize;
        (own, self.kept[own] as usize == cell)
    }

    /// The cells of the whole that are not computed, each with the one whose image it is and how that is turned.
    pub fn beyond(&self) -> impl Iterator<Item = (usize, usize, Turn)> {
        let all = self.cells.iter().enumerate();
        all.map(|(cell, (own, image))| (cell, self.kept[*own as usize] as usize, self.turn(*image)))
            .filter(|(cell, own, _)| cell != own)
    }

    /// The computed node that stands for this one of the whole.
    pub fn computed_node(&self, node: u32) -> u32 {
        self.nodes[node as usize].0
    }

    pub fn density_at(&self, density: &[f64], node: usize) -> f64 {
        density[self.nodes[node].0 as usize]
    }

    /// At a node of the whole mesh that belongs to a cell, under a load
    pub fn displacement_at(&self, u: &[[f64; 3]], node: usize, load: usize) -> [f64; 3] {
        let (own, image) = self.nodes[node];
        of_load(&self.images, load)[image as usize].vector(u[own as usize])
    }

    /// What all cells around a node of the whole mesh answer, from what the computed ones do. On a plane those behind it
    /// add theirs.
    pub fn answer_at(&self, answer: &[[f64; 3]], node: usize, load: usize) -> [f64; 3] {
        let images = of_load(&self.images, load);
        let (own, image) = self.nodes[node];
        let force = answer[own as usize];
        let all = match self.planes.binary_search_by_key(&own, |plane| plane.node) {
            Ok(at) => self.planes[at].images.iter().fold([0.0; 3], |sum, image| {
                let there = images[*image as usize].vector(force);
                std::array::from_fn(|c| sum[c] + there[c])
            }),
            Err(_) => force,
        };
        images[image as usize].vector(all)
    }

    /// From the computed nodes to all nodes of the whole mesh: one value each, or the three of a displacement under a load.
    /// 0 for nodes without a cell.
    pub fn unfold<const N: usize>(&self, values: &[[f64; N]], load: usize) -> Result<Vec<[f64; N]>, JobError> {
        let images = of_load(&self.images, load);
        let mut all = try_vec([0.0; N], self.nodes.len())?;
        for (to, (node, image)) in all.iter_mut().zip(&self.nodes).filter(|(_, n)| n.0 != NONE) {
            let value = values[*node as usize];
            *to = match value.as_slice() {
                [x, y, z] => {
                    let there = images[*image as usize].vector([*x, *y, *z]);
                    std::array::from_fn(|c| there[c])
                }
                _ => value,
            };
        }
        Ok(all)
    }
}

/// Puts two groups of numbers together; the smallest stands for all.
fn join(group: &mut [u32], a: u32, b: u32) {
    let root = |group: &mut [u32], mut i: u32| {
        while group[i as usize] != i {
            group[i as usize] = group[group[i as usize] as usize];
            i = group[i as usize];
        }
        i
    };
    let (a, b) = (root(group, a), root(group, b));
    group[a.max(b) as usize] = a.min(b);
}
