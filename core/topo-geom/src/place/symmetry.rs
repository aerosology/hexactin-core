use super::bolt::holes;
use super::shape::Shape;
use super::tree::Tree;
use super::zone::distance;
use super::{Checked, FaceCondition, Mass, Spot};
use crate::Surface;
use crate::memory::room_for;
use crate::scan::bad;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError};
use topo_core::problem::Problem;
use topo_core::symmetry::{Image, Loads as Kind, Symmetry, Turn};

/// Mirrored across the planes normal to x, y and z, across those between two axes (x = y, x = -y, then the same for y
/// and z, and for z and x), and turned by 90° about x, y and z.
pub fn turns() -> [Turn; 12] {
    std::array::from_fn(|n| match n {
        0..3 => Turn::mirror(n),
        3..9 => {
            let first = (n - 3) / 2;
            Turn::diagonal([first, (first + 1) % 3], n % 2 == 0)
        }
        _ => Turn::quarter(n - 9),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allowed {
    No,
    /// The part falls onto itself, but its loads or supports do not.
    ByPart,
    /// Its loads and supports do as well. Zones do not count: the solver mirrors them.
    ByAll,
    /// Its supports do, and its loads are reversed.
    Reversing,
    /// Its supports do, and each of its loads by itself is kept or reversed, but not all of them together.
    ByEach,
}

impl Allowed {
    /// Of a part that falls onto itself, by what becomes of its loads
    fn of(loads: Option<Kind>) -> Self {
        match loads {
            None => Self::ByPart,
            Some(Kind::Kept) => Self::ByAll,
            Some(Kind::Reversed) => Self::Reversing,
        }
    }
}

/// Two places closer than this share of the diagonal of the part are the same. The flats that stand for a round face
/// lie differently on both sides of a plane; this is a sixth of a cell when the part is 100,000 cubes.
const SAME: f64 = 2e-3;

/// Triangles lower than this share of the diagonal have no reliable normal and are left out.
const SLIM: f64 = 1e-6;

/// Faces with areas closer than this are the same, for the same reason.
const SAME_AREA: f64 = 0.01;

/// For forces, stiffnesses and lengths: the page rounds directions to four digits.
const SAME_VALUE: f64 = 1e-6;

/// Spots are numbers of the user, not triangles, so they agree better than [`SAME`]; this leaves room for rounded ones.
const SAME_SPOT: f64 = 1e-4;

/// Whether each of the [`turns`] is allowed. Refuses the same conditions as [`place`](super::place).
pub fn symmetries(
    surface: &Surface,
    conditions: &[FaceCondition],
    together: &[Vec<usize>],
    cx: &Context<'_>,
) -> Result<[Allowed; 12], JobError> {
    let shape = Shape::new(surface, cx)?;
    let loads = Loads::new(surface, &shape, conditions, together, cx)?;
    let part = Pieces::new(&shape, None, cx)?;
    let mut all = [Allowed::No; 12];
    for (turn, allowed) in turns().into_iter().zip(&mut all) {
        if part.falls_onto(&part, turn, cx)? {
            *allowed = match loads.after(turn, cx)? {
                None if loads.each_after(turn, cx)?.is_some() => Allowed::ByEach,
                loads => Allowed::of(loads),
            };
        }
    }
    Ok(all)
}

/// Whether the part is the same on both sides of its middle along x, y and z.
pub fn is_mirrored(surface: &Surface, cx: &Context<'_>) -> Result<[bool; 3], JobError> {
    let shape = Shape::new(surface, cx)?;
    let part = Pieces::new(&shape, None, cx)?;
    let mut all = [false; 3];
    for (axis, mirrored) in all.iter_mut().enumerate() {
        *mirrored = part.falls_onto(&part, Turn::mirror(axis), cx)?;
    }
    Ok(all)
}

/// For each load, what the chosen turns make of it. Refuses a turn that the part does not have. Unless `each` load may be kept or
/// reversed for itself, a turn has to do the same to all of them.
pub fn images(
    surface: &Surface,
    conditions: &[FaceCondition],
    together: &[Vec<usize>],
    chosen: &[Turn],
    each: bool,
    cx: &Context<'_>,
) -> Result<Vec<Vec<Image>>, JobError> {
    let shape = Shape::new(surface, cx)?;
    let loads = Loads::new(surface, &shape, conditions, together, cx)?;
    let part = Pieces::new(&shape, None, cx)?;
    let count = together.len().max(1);
    let mut all = vec![vec![]; count];
    for turn in chosen {
        if !part.falls_onto(&part, *turn, cx)? {
            return bad("the part does not have the symmetry that was chosen for its design");
        }
        let kinds = match loads.after(*turn, cx)? {
            None if each => loads.each_after(*turn, cx)?,
            kind => kind.map(|kind| vec![kind; count]),
        };
        for (load, images) in all.iter_mut().enumerate() {
            images.push(Image {
                turn: *turn,
                loads: kinds.as_ref().map(|kinds| kinds[load]),
            });
        }
    }
    Ok(all)
}

/// For each condition the number of the one that is its image
type Images = Vec<usize>;
/// The same as pairs of a condition and its image, in any order
type Pairs = Vec<[usize; 2]>;

/// For the planes normal to x, y and z through the middle of the part: what mirroring makes of the loads if the part and
/// its supports fall onto themselves.
pub(crate) fn mirrored_loads(
    surface: &Surface,
    conditions: &[FaceCondition],
    cx: &Context<'_>,
) -> Result<[Option<(Kind, Images)>; 3], JobError> {
    let shape = Shape::new(surface, cx)?;
    let loads = Loads::new(surface, &shape, conditions, &[], cx)?;
    let part = Pieces::new(&shape, None, cx)?;
    let mut all = [None, None, None];
    for (axis, own) in all.iter_mut().enumerate() {
        if part.falls_onto(&part, Turn::mirror(axis), cx)? {
            *own = loads.images(Turn::mirror(axis), cx)?.map(|(kind, pairs)| {
                let mut images: Images = (0..conditions.len()).collect();
                pairs.into_iter().for_each(|[one, image]| images[one] = image);
                (kind, images)
            });
        }
    }
    Ok(all)
}

/// What the solver may make of the chosen turns: mirrorings that keep or reverse the loads halve the grid. `each` as for [`images`].
pub fn symmetry(
    surface: &Surface,
    conditions: &[FaceCondition],
    together: &[Vec<usize>],
    chosen: &[Turn],
    each: bool,
    cx: &Context<'_>,
) -> Result<Symmetry, JobError> {
    Ok(halved(
        chosen,
        &images(surface, conditions, together, chosen, each, cx)?,
    ))
}

/// The same from what [`images`] gives
pub(crate) fn halved(chosen: &[Turn], images: &[Vec<Image>]) -> Symmetry {
    let along = |images: &Vec<Image>| {
        let of = |axis| images.iter().find(|image| image.turn == Turn::mirror(axis));
        [0, 1, 2].map(|axis| of(axis)?.loads)
    };
    halved_along(chosen, &images.iter().map(along).collect::<Vec<_>>())
}

/// The half along the axes given for itself, whose forces go on beyond the plane like this. The part, its loads and its
/// supports have to share the planes.
pub fn half_alone(
    surface: &Surface,
    conditions: &[FaceCondition],
    together: &[Vec<usize>],
    half: [Option<Kind>; 3],
    cx: &Context<'_>,
) -> Result<Symmetry, JobError> {
    let is_bolt = |c: &FaceCondition| match c {
        FaceCondition::Within { condition, .. } => matches!(**condition, FaceCondition::Bolt { .. }),
        _ => matches!(c, FaceCondition::Bolt { .. }),
    };
    if conditions.iter().any(is_bolt) {
        return bad("what a bolt touches is only known for the whole part");
    }
    let chosen: Vec<_> = (0..3).filter(|d| half[*d].is_some()).map(Turn::mirror).collect();
    let symmetry = symmetry(surface, conditions, together, &chosen, false, cx)?;
    if symmetry.copies() < 1 << chosen.len() {
        return bad("the loads or supports are not the same on both sides of the part");
    }
    Ok(symmetry.moving(half.map(|like| like.unwrap_or(Kind::Kept))))
}

/// `images`: along each axis what becomes of a load, for one or several
fn halved_along(chosen: &[Turn], images: &[[Option<Kind>; 3]]) -> Symmetry {
    let reversed = images
        .iter()
        .map(|image| image.map(|loads| loads == Some(Kind::Reversed)));
    Symmetry::new(chosen, images[0].map(|loads| loads.is_some())).with_reversed(reversed.collect())
}

/// Like [`symmetries`] for a box of cubes. A mirror plane has to lie between two of its cells.
pub fn symmetries_of_box(grid: &Grid, problem: &Problem) -> [Allowed; 12] {
    turns().map(|turn| {
        let lies_in_cells = (0..3).any(|d| turn == Turn::mirror(d) && !grid.cells[d].is_multiple_of(2));
        if lies_in_cells || !turn.keeps_grid(grid) {
            Allowed::No
        } else {
            Allowed::of(turn.loads(grid, problem))
        }
    })
}

/// Like [`symmetry`] for a box of cubes.
pub fn symmetry_of_box(grid: &Grid, problem: &Problem, chosen: &[Turn]) -> Result<Symmetry, JobError> {
    let allowed = symmetries_of_box(grid, problem);
    let of = |turn: Turn| {
        turns()
            .iter()
            .position(|t| *t == turn)
            .map_or(Allowed::No, |n| allowed[n])
    };
    if chosen.iter().any(|turn| of(*turn) == Allowed::No) {
        return bad("the grid does not have the symmetry that was chosen for its design");
    }
    let image = |d| match of(Turn::mirror(d)) {
        Allowed::ByAll => Some(Kind::Kept),
        Allowed::Reversing => Some(Kind::Reversed),
        // A box has one load.
        Allowed::ByEach | Allowed::ByPart | Allowed::No => None,
    };
    Ok(halved_along(chosen, &[[0, 1, 2].map(image)]))
}

/// The cells along each axis that a grid needs so that it falls onto itself, with a border between cells in the middle
/// of what is mirrored along an axis.
pub fn counts(mut count: [f64; 3], chosen: &[Turn]) -> [f64; 3] {
    // One change can ask for another, at most twice over three axes.
    for _ in 0..3 {
        for turn in chosen {
            for d in 0..3 {
                let (to, _) = turn.axis(d);
                let most = count[d].max(count[to]);
                (count[d], count[to]) = (most, most);
                if *turn == Turn::mirror(d) {
                    count[d] = 2.0 * (0.5 * count[d]).ceil();
                }
            }
        }
    }
    count
}

/// Whether the turn lays each of the masses on one that is the same.
pub(crate) fn masses_fall_onto_themselves(
    surface: &Surface,
    masses: &[Mass],
    turn: Turn,
    cx: &Context<'_>,
) -> Result<bool, JobError> {
    let shape = Shape::new(surface, cx)?;
    let pulls: Vec<_> = masses.iter().map(|one| one.pull.clone()).collect();
    let on_faces = Loads::new(surface, &shape, &pulls, &[], cx)?.on_faces;
    let mut left: Vec<_> = on_faces.iter().zip(masses).collect();
    for (pull, mass) in on_faces.iter().zip(masses) {
        let mut image = None;
        for (n, (other, there)) in left.iter().enumerate() {
            if (mass.mass - there.mass).abs() <= SAME_VALUE * there.mass
                && shape.is_image(mass.at, there.at, turn)
                && pull.spot_falls_onto(other, turn)
                && pull.pieces.falls_onto(&other.pieces, turn, cx)?
            {
                image = Some(n);
                break;
            }
        }
        let Some(image) = image else {
            return Ok(false);
        };
        left.swap_remove(image);
    }
    Ok(true)
}

impl Shape {
    /// Whether the turn about the middle of the part lays the first place, which may lie beside the part, on the second.
    fn is_image(&self, at: Vec3, there: Vec3, turn: Turn) -> bool {
        let middle = scale(add(self.min, self.max), 0.5);
        let image = add(turn.vector(sub(at, middle)), middle);
        length(sub(image, there)) <= SAME_SPOT * length(sub(self.max, self.min))
    }
}

struct Pieces<'a> {
    shape: &'a Shape,
    triangles: Vec<u32>,
    area: f64,
    tree: Tree,
}

impl<'a> Pieces<'a> {
    fn new(shape: &'a Shape, triangles: Option<&[u32]>, cx: &Context<'_>) -> Result<Self, JobError> {
        let count = triangles.map_or(shape.triangles.len(), <[u32]>::len);
        let mut own = room_for(count)?;
        own.extend((0..count as u32).map(|n| triangles.map_or(n, |t| t[n as usize])));
        let tree = Tree::new(count, &|n| shape.triangles[own[n as usize] as usize], cx)?;
        Ok(Self {
            shape,
            area: shape.area(&own),
            triangles: own,
            tree,
        })
    }

    /// Whether the image of these triangles lies on the others and is as large. Places on triangles count, not corners:
    /// the image may be divided differently. They must face the same way, or a hole through a thin sheet would seem to
    /// lie on the sheet.
    fn falls_onto(&self, others: &Self, turn: Turn, cx: &Context<'_>) -> Result<bool, JobError> {
        let Shape { min, max, .. } = self.shape;
        let extent = sub(*max, *min);
        let diagonal = length(extent);
        let near = SAME * diagonal;
        if !turn.keeps_box(|a, b| (extent[a] - extent[b]).abs() <= 2.0 * near)
            || (self.area - others.area).abs() > SAME_AREA * others.area
        {
            return Ok(false);
        }
        let middle = scale(add(*min, *max), 0.5);
        let corners = |n: u32| others.shape.triangles[others.triangles[n as usize] as usize];
        let lies_there = |t: u32| {
            let own = self.shape.triangles[t as usize];
            let [a, b, c] = own.map(|p| turn.vector(sub(p, middle)));
            let Some(normal) = normal(own, SLIM * diagonal) else {
                return true;
            };
            let normal = turn.vector(normal);
            let half = |a: Vec3, b: Vec3| scale(add(a, b), 0.5);
            let third = scale(add(add(a, b), c), 1.0 / 3.0);
            for p in [third, half(a, b), half(b, c), half(c, a)] {
                let p = add(p, middle);
                let far = |n: u32| {
                    let there = corners(n);
                    let across = cross(sub(there[1], there[0]), sub(there[2], there[0]));
                    // Within 60°
                    if dot(across, normal) > 0.5 * length(across) {
                        distance(p, there)
                    } else {
                        f64::INFINITY
                    }
                };
                if !others.tree.any_within(p, near, &far) {
                    return false;
                }
            }
            true
        };
        let all = AtomicBool::new(true);
        cx.pool.run(self.triangles.len(), 64, &|n| {
            if all.load(Relaxed) && cx.check_cancelled().is_ok() && !lies_there(self.triangles[n]) {
                all.store(false, Relaxed);
            }
        });
        cx.check_cancelled()?;
        Ok(all.into_inner())
    }
}

/// Of length 1; `None` for a triangle that is lower than `slim`.
fn normal([a, b, c]: [Vec3; 3], slim: f64) -> Option<Vec3> {
    let across = cross(sub(b, a), sub(c, a));
    let longest = [sub(b, a), sub(c, b), sub(a, c)]
        .map(length)
        .into_iter()
        .fold(0.0, f64::max);
    let twice = length(across);
    (twice > slim * longest).then(|| scale(across, 1.0 / twice))
}

struct Load<'a> {
    /// Of the condition
    number: usize,
    condition: FaceCondition,
    /// All of its faces, also around a spot.
    pieces: Pieces<'a>,
    spot: Option<Spot>,
    /// Those of the holes of a bolt.
    axes: Vec<usize>,
    /// Whether it belongs to each load
    belongs: Vec<bool>,
}

struct Loads<'a> {
    on_faces: Vec<Load<'a>>,
    /// Beside each load, or a single one without any
    body_forces: Vec<Vec3>,
}

impl<'a> Loads<'a> {
    fn new(
        surface: &Surface,
        shape: &'a Shape,
        conditions: &[FaceCondition],
        together: &[Vec<usize>],
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let (mut on_faces, mut body_forces) = (vec![], vec![[0.0; 3]; together.len().max(1)]);
        for (n, one) in Checked::new(conditions, shape, cx)?.into_iter().enumerate() {
            let Checked {
                condition,
                triangles,
                spot,
                ..
            } = one;
            let axes = match condition {
                FaceCondition::Zone { .. } | FaceCondition::ZoneIn { .. } | FaceCondition::ZoneInside { .. } => {
                    continue;
                }
                FaceCondition::BodyForce { force } => {
                    let is_named = together.iter().any(|load| load.contains(&n));
                    for (load, sum) in body_forces.iter_mut().enumerate() {
                        if !is_named || together[load].contains(&n) {
                            *sum = add(*sum, *force);
                        }
                    }
                    continue;
                }
                FaceCondition::Bolt { triangles, .. } => {
                    let stretch = spot.as_ref().map(|(spot, _)| spot);
                    holes(surface, triangles, stretch, cx)?
                        .iter()
                        .map(|hole| hole.axis)
                        .collect()
                }
                _ => vec![],
            };
            on_faces.push(Load {
                number: n,
                condition: condition.clone(),
                pieces: Pieces::new(shape, Some(&triangles), cx)?,
                spot: spot.map(|(spot, _)| spot),
                axes,
                belongs: together.iter().map(|load| load.contains(&n)).collect(),
            });
        }
        Ok(Self { on_faces, body_forces })
    }

    /// What the turn makes of them; `None` if they and the supports do not fall onto themselves.
    fn after(&self, turn: Turn, cx: &Context<'_>) -> Result<Option<Kind>, JobError> {
        Ok(self.images(turn, cx)?.map(|(kind, _)| kind))
    }

    /// The same with the numbers of each condition and its image.
    fn images(&self, turn: Turn, cx: &Context<'_>) -> Result<Option<(Kind, Pairs)>, JobError> {
        for kind in [Kind::Kept, Kind::Reversed] {
            if let Some(pairs) = self.pairs(turn, kind, None, cx)? {
                return Ok(Some((kind, pairs)));
            }
        }
        Ok(None)
    }

    /// As [`Loads::after`], for each load by itself. `None` if one of them does not fall onto itself.
    fn each_after(&self, turn: Turn, cx: &Context<'_>) -> Result<Option<Vec<Kind>>, JobError> {
        let count = self.on_faces.first().map_or(0, |one| one.belongs.len());
        let mut all = vec![];
        for load in 0..count {
            let mut found = None;
            for kind in [Kind::Kept, Kind::Reversed] {
                if found.is_none() && self.pairs(turn, kind, Some(load), cx)?.is_some() {
                    found = Some(kind);
                }
            }
            match found {
                Some(kind) => all.push(kind),
                None => return Ok(None),
            }
        }
        Ok((count > 0).then_some(all))
    }

    /// `None` if the image of one is no other of them. Two that are the same count twice. With `load` only the forces of this one act.
    fn pairs(&self, turn: Turn, kind: Kind, load: Option<usize>, cx: &Context<'_>) -> Result<Option<Pairs>, JobError> {
        let mut body_forces = self.body_forces.iter().enumerate();
        let acting = |(n, _): &(usize, &Vec3)| load.is_none_or(|load| load == *n);
        if body_forces.any(|one| acting(&one) && !close(kind.of(turn.vector(*one.1)), *one.1)) {
            return Ok(None);
        }
        let mut pairs = vec![];
        let acts = |one: &&Load<'_>| {
            let is_force = matches!(
                one.condition,
                FaceCondition::Force { .. } | FaceCondition::ForceAt { .. }
            );
            load.is_none_or(|load| !is_force || one.belongs[load])
        };
        let mut left: Vec<_> = self.on_faces.iter().filter(acts).collect();
        for one in self.on_faces.iter().filter(acts) {
            let mut image = None;
            for (n, other) in left.iter().enumerate() {
                // One of uncertain direction has to be its own image: two of them do not turn together.
                if (one.condition.aim().is_none() || one.number == other.number)
                    && (load.is_some() || one.belongs == other.belongs)
                    && same_values(&one.condition, &other.condition, turn, kind, &one.axes)
                    && one.spot_falls_onto(other, turn)
                    && one.place_falls_onto(other, turn)
                    && one.pieces.falls_onto(&other.pieces, turn, cx)?
                {
                    image = Some(n);
                    break;
                }
            }
            let Some(image) = image else {
                return Ok(None);
            };
            pairs.push([one.number, left.swap_remove(image).number]);
        }
        Ok(Some(pairs))
    }
}

impl Load<'_> {
    /// Of a force beside its faces
    fn place_falls_onto(&self, other: &Self, turn: Turn) -> bool {
        let (FaceCondition::ForceAt { at, .. }, FaceCondition::ForceAt { at: there, .. }) =
            (&self.condition, &other.condition)
        else {
            return true;
        };
        self.pieces.shape.is_image(*at, *there, turn)
    }

    fn spot_falls_onto(&self, other: &Self, turn: Turn) -> bool {
        let (Some(one), Some(there)) = (&self.spot, &other.spot) else {
            return self.spot.is_none() && other.spot.is_none();
        };
        let Shape { min, max, .. } = self.pieces.shape;
        let middle = scale(add(*min, *max), 0.5);
        let image = |p: Vec3| add(turn.vector(sub(p, middle)), middle);
        let near = SAME_SPOT * length(sub(*max, *min));
        match (one, there) {
            (Spot::Ball { center, radius }, Spot::Ball { center: c, radius: r }) => {
                length(sub(image(*center), *c)) <= near && (radius - r).abs() <= near
            }
            // Only the planes count, not where in them the points lie.
            (Spot::Stretch { from, to }, Spot::Stretch { from: low, to: high }) => {
                let [from, to] = [from, to].map(|p| image(*p));
                let long = length(sub(to, from));
                let way = scale(sub(to, from), 1.0 / long);
                // Where in the part, as beyond it they do not matter.
                let reach = 0.5 * (0..3).map(|d| way[d].abs() * (max[d] - min[d])).sum::<f64>();
                let at = |p: Vec3| dot(sub(p, middle), way).clamp(-reach, reach);
                let is = |p: &Vec3, q: Vec3| (at(*p) - at(q)).abs() <= near;
                length(cross(way, sub(*high, *low))) <= near
                    && (is(low, from) && is(high, to) || is(low, to) && is(high, from))
            }
            _ => false,
        }
    }
}

/// Whether `other` does what the image of `one` would do. `axes` are those of the holes of a bolt.
fn same_values(one: &FaceCondition, other: &FaceCondition, turn: Turn, kind: Kind, axes: &[usize]) -> bool {
    let vector = |v| kind.of(turn.vector(v));
    use FaceCondition::{Bolt, Fixed, Force, ForceAt, Output, Spring};
    match (one, other) {
        (Fixed { components: a, .. }, Fixed { components: b, .. }) => turn.along_axes(*a) == *b,
        // Across a plane normal to an axis, one of uncertain direction is the sum of forces that are each kept or reversed.
        (
            Force { force: a, per, aim, .. },
            Force {
                force: b,
                per: p,
                aim: there,
                ..
            },
        ) => {
            per == p
                && close(vector(*a), *b)
                && aim == there
                && (aim.is_none() || turn.is_mirror() && turn.keeps_axes())
        }
        (ForceAt { force: a, .. }, ForceAt { force: b, .. })
        | (Output { direction: a, .. }, Output { direction: b, .. }) => close(vector(*a), *b),
        (
            Spring { stiffness: a, per, .. },
            Spring {
                stiffness: b, per: p, ..
            },
        ) => per == p && close(turn.along_axes(*a), *b),
        (
            Bolt { head, ends, .. },
            Bolt {
                head: h, ends: there, ..
            },
        ) if kind == Kind::Kept => {
            let image = |axis: &usize| {
                let [low, high] = *ends;
                if turn.axis(*axis).1 { [high, low] } else { [low, high] }
            };
            let same_head = match (head, h) {
                (Some(a), Some(b)) => (a - b).abs() <= SAME_VALUE * b,
                (a, b) => a.is_none() && b.is_none(),
            };
            same_head && axes.iter().all(|axis| image(axis) == *there)
        }
        _ => false,
    }
}

fn close(a: Vec3, b: Vec3) -> bool {
    length(sub(a, b)) <= SAME_VALUE * length(b)
}
