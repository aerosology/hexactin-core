//! VTK files of the old kind ("legacy"), versions 1 to 5, as text and binary, and what they share with `.vtu`.

use super::{Element, Place, Raw, quadratic};
use crate::memory::{CHUNK, push, room_for};
use crate::scan::{Scanner, Type, bad, index, points, quoted, text};
use std::collections::BTreeMap;
use topo_core::discretization::CellKind::*;
use topo_core::job::{Context, JobError};

/// More different values than this in an array are numbers of cells, not of groups.
const MOST_GROUPS: usize = 256;

/// Cells as VTK keeps them. `ends[c]` is where the nodes of cell `c` end in `nodes`.
#[derive(Default)]
pub struct Cells {
    pub nodes: Vec<f64>,
    pub ends: Vec<f64>,
    pub types: Vec<f64>,
}

impl Cells {
    /// Adds the cells to `raw`, their nodes counted from `first`; returns the place of each.
    pub fn add_to(&self, raw: &mut Raw, first: usize, cx: &Context<'_>) -> Result<Vec<Place>, JobError> {
        if self.ends.len() != self.types.len() {
            return bad(format!(
                "the file has {} cells, but the types of {}",
                self.ends.len(),
                self.types.len()
            ));
        }
        let mut places = room_for(self.types.len())?;
        let mut start = 0;
        for (c, (end, kind)) in self.ends.iter().zip(&self.types).enumerate() {
            if c % CHUNK == 0 {
                cx.check_cancelled()?;
            }
            let Some(listed) = index(*end).and_then(|end| self.nodes.get(start..end)) else {
                return bad(format!(
                    "the nodes of cell {c} (counted from 0) lie outside of the list"
                ));
            };
            start += listed.len();
            let element = match *kind as i64 {
                0 | 2 | 4 | 6 | 7 => Element::Minor(listed.len()),
                1 => Element::Minor(1),
                3 => Element::Minor(2),
                5 => Element::Triangle,
                8 | 9 => Element::Quadrilateral,
                10 => Element::Cell(Tetrahedron),
                11 | 12 => Element::Cell(Hexahedron),
                13 => Element::Cell(Prism),
                14 => Element::Cell(Pyramid),
                other @ (21..=37 | 60..=81) => return quadratic(format_args!("VTK type {other}")),
                other => return bad(format!("cells of VTK type {other} cannot be computed")),
            };
            if listed.len() != element.nodes() {
                return bad(format!(
                    "cell {c} (counted from 0) has {} nodes instead of {}",
                    listed.len(),
                    element.nodes()
                ));
            }
            if let Element::Minor(_) = element {
                push(&mut places, Place::Nowhere)?;
                continue;
            }
            let mut nodes = [0; 8];
            for (n, x) in nodes.iter_mut().zip(listed) {
                match index(*x).and_then(|x| u32::try_from(x.checked_add(first)?).ok()) {
                    Some(x) => *n = x,
                    None => return bad(format!("cell {c} (counted from 0) uses node {x}, which cannot be")),
                }
            }
            // Pixels and voxels count row by row.
            if *kind as i64 == 8 || *kind as i64 == 11 {
                nodes.swap(2, 3);
                nodes.swap(6, 7);
            }
            push(&mut places, raw.add(element, &nodes[..element.nodes()])?)?;
        }
        Ok(places)
    }
}

/// Whole numbers at the cells, such as materials, become one group for each value.
pub fn add_groups(raw: &mut Raw, name: &str, values: &[f64], places: &[Place]) -> Result<(), JobError> {
    let mut members: BTreeMap<i64, Vec<Place>> = BTreeMap::new();
    for (value, place) in values.iter().zip(places) {
        push(members.entry(*value as i64).or_default(), *place)?;
        if members.len() > MOST_GROUPS {
            return Ok(());
        }
    }
    for (value, places) in members {
        let group = raw.group(&format!("{name} {value}"))?;
        for place in places {
            group.add(place)?;
        }
    }
    Ok(())
}

fn type_of(name: &[u8]) -> Option<Type> {
    Some(match name.to_ascii_lowercase().as_slice() {
        b"char" | b"vtktypeint8" => Type::I8,
        b"unsigned_char" | b"vtktypeuint8" => Type::U8,
        b"short" | b"vtktypeint16" => Type::I16,
        b"unsigned_short" | b"vtktypeuint16" => Type::U16,
        b"int" | b"vtktypeint32" => Type::I32,
        b"unsigned_int" | b"vtktypeuint32" => Type::U32,
        b"long" | b"vtkidtype" | b"vtktypeint64" => Type::I64,
        b"unsigned_long" | b"vtktypeuint64" => Type::U64,
        b"float" => Type::F32,
        b"double" => Type::F64,
        _ => return None,
    })
}

struct Source<'a> {
    scan: Scanner<'a>,
    binary: bool,
}

impl Source<'_> {
    fn kind(&mut self) -> Result<Type, JobError> {
        let name = self.scan.word()?;
        match type_of(name) {
            Some(kind) => Ok(kind),
            None => self
                .scan
                .fail(format_args!("numbers of type {} cannot be read", quoted(name))),
        }
    }

    fn array(&mut self, len: Option<usize>, kind: Type) -> Result<Vec<f64>, JobError> {
        let Some(len) = len.filter(|n| *n <= self.scan.bytes.len()) else {
            return self.scan.fail("the file is too short for this array");
        };
        self.scan.line();
        if self.binary {
            return kind.read_all(self.scan.take(len.saturating_mul(kind.size()))?, true);
        }
        let mut out = room_for(len)?;
        for _ in 0..len {
            out.push(self.scan.number()?);
        }
        Ok(out)
    }
}

pub fn read(bytes: &[u8], cx: &Context<'_>) -> Result<Raw, JobError> {
    let mut source = Source {
        scan: Scanner::new(bytes),
        binary: false,
    };
    source.scan.skip_space();
    source.scan.line();
    source.scan.line();
    let format = source.scan.word()?;
    source.binary = format.eq_ignore_ascii_case(b"BINARY");
    source.scan.expect("DATASET")?;
    let set = source.scan.word()?;
    if !set.eq_ignore_ascii_case(b"UNSTRUCTURED_GRID") {
        return bad(format!(
            "the VTK file holds {}; only UNSTRUCTURED_GRID is a mesh of cells",
            quoted(set)
        ));
    }

    let mut raw = Raw::default();
    let mut cells = Cells::default();
    let mut arrays: Vec<(String, Vec<f64>)> = Vec::new();
    // Of the arrays that follow: how many values, and whether they belong to the cells.
    let (mut len, mut at_cells) = (0usize, false);
    while source.scan.peek().is_some() {
        cx.check_cancelled()?;
        let word = source.scan.word()?.to_ascii_uppercase();
        match word.as_slice() {
            b"POINTS" => {
                let count: usize = source.scan.number()?;
                let kind = source.kind()?;
                raw.points = points(&source.array(count.checked_mul(3), kind)?)?;
            }
            b"CELLS" => {
                let (count, size): (usize, usize) = (source.scan.number()?, source.scan.number()?);
                let here = source.scan.at;
                source.scan.line();
                if source.scan.peek().is_some_and(|w| w.eq_ignore_ascii_case(b"OFFSETS")) {
                    // Since version 5: as many offsets as `count` says, the first one 0.
                    source.scan.word()?;
                    let kind = source.kind()?;
                    cells.ends = source.array(Some(count), kind)?;
                    if !cells.ends.is_empty() {
                        cells.ends.remove(0);
                    }
                    source.scan.expect("CONNECTIVITY")?;
                    let kind = source.kind()?;
                    cells.nodes = source.array(Some(size), kind)?;
                } else {
                    // Before: each cell begins with its number of nodes.
                    source.scan.at = here;
                    let mixed = source.array(Some(size), Type::I32)?;
                    let mut at = 0;
                    for c in 0..count {
                        let nodes = mixed.get(at).and_then(|n| index(*n));
                        let Some(nodes) = nodes.and_then(|n| mixed.get(at + 1..at + 1 + n)) else {
                            return bad(format!("the nodes of cell {c} (counted from 0) are not complete"));
                        };
                        at += 1 + nodes.len();
                        for n in nodes {
                            push(&mut cells.nodes, *n)?;
                        }
                        push(&mut cells.ends, cells.nodes.len() as f64)?;
                    }
                }
            }
            b"CELL_TYPES" => {
                let count = source.scan.number()?;
                cells.types = source.array(Some(count), Type::I32)?;
            }
            b"CELL_DATA" | b"POINT_DATA" => {
                len = source.scan.number()?;
                at_cells = word == b"CELL_DATA";
            }
            b"SCALARS" => {
                let name = text(source.scan.word()?);
                let kind = source.kind()?;
                let components = source.scan.line();
                let components = crate::scan::number(components).unwrap_or(1usize);
                source.scan.expect("LOOKUP_TABLE")?;
                source.scan.word()?;
                let values = source.array(len.checked_mul(components), kind)?;
                if at_cells && kind.whole() && components == 1 {
                    push(&mut arrays, (name, values))?;
                }
            }
            b"LOOKUP_TABLE" => {
                source.scan.word()?;
                let size: usize = source.scan.number()?;
                source.array(size.checked_mul(4), if source.binary { Type::U8 } else { Type::F32 })?;
            }
            b"VECTORS" | b"NORMALS" | b"TENSORS" => {
                source.scan.word()?;
                let kind = source.kind()?;
                source.array(len.checked_mul(if word == b"TENSORS" { 9 } else { 3 }), kind)?;
            }
            b"TEXTURE_COORDINATES" => {
                source.scan.word()?;
                let components: usize = source.scan.number()?;
                let kind = source.kind()?;
                source.array(len.checked_mul(components), kind)?;
            }
            b"FIELD" => {
                source.scan.word()?;
                for _ in 0..source.scan.number::<usize>()? {
                    if source.scan.peek().is_some_and(|w| w == b"METADATA") {
                        skip_metadata(&mut source.scan);
                    }
                    let name = text(source.scan.word()?);
                    let (components, count): (usize, usize) = (source.scan.number()?, source.scan.number()?);
                    let kind = source.kind()?;
                    let values = source.array(components.checked_mul(count), kind)?;
                    if at_cells && kind.whole() && components == 1 {
                        push(&mut arrays, (name, values))?;
                    }
                }
            }
            b"METADATA" => skip_metadata(&mut source.scan),
            _ => return source.scan.fail(format_args!("{} is not known here", quoted(&word))),
        }
    }
    let places = cells.add_to(&mut raw, 0, cx)?;
    for (name, values) in arrays {
        add_groups(&mut raw, &name, &values, &places)?;
    }
    Ok(raw)
}

/// Names of components and the like, up to the next empty line.
fn skip_metadata(scan: &mut Scanner) {
    scan.line();
    while scan.rest() > 0 && !scan.line().is_empty() {}
}
