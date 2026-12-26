//! Gmsh files, versions 2.2 and 4.1, as text and binary.

use super::{Element, Labels, Place, Raw, quadratic};
use crate::memory::{CHUNK, Table, number_of, push};
use crate::scan::{Scanner, bad, find, quoted, text, usable};
use std::collections::BTreeMap;
use topo_core::discretization::CellKind::*;
use topo_core::job::{Context, JobError};

struct Source<'a> {
    scan: Scanner<'a>,
    binary: bool,
    big: bool,
}

impl Source<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], JobError> {
        let mut out = [0; N];
        out.copy_from_slice(self.scan.take(N)?);
        if self.big {
            out.reverse();
        }
        Ok(out)
    }

    fn int(&mut self) -> Result<i64, JobError> {
        if self.binary {
            Ok(i64::from(i32::from_le_bytes(self.bytes()?)))
        } else {
            self.scan.number()
        }
    }

    fn size(&mut self) -> Result<u64, JobError> {
        if self.binary {
            Ok(u64::from_le_bytes(self.bytes()?))
        } else {
            self.scan.number()
        }
    }

    fn double(&mut self) -> Result<f64, JobError> {
        if !self.binary {
            return self.scan.coordinate();
        }
        let x = f64::from_le_bytes(self.bytes()?);
        if usable(x) {
            Ok(x)
        } else {
            bad(format!(
                "the coordinate before byte {} is not a usable number",
                self.scan.at
            ))
        }
    }
}

fn element(number: i64) -> Result<Element, JobError> {
    Ok(match number {
        1 => Element::Minor(2),
        2 => Element::Triangle,
        3 => Element::Quadrilateral,
        4 => Element::Cell(Tetrahedron),
        5 => Element::Cell(Hexahedron),
        6 => Element::Cell(Prism),
        7 => Element::Cell(Pyramid),
        15 => Element::Minor(1),
        _ => return quadratic(format_args!("Gmsh type {number}")),
    })
}

/// By dimension and number.
#[derive(Default)]
struct Physical {
    names: BTreeMap<(i64, i64), String>,
}

impl Physical {
    fn put(&self, raw: &mut Raw, dimension: i64, tag: i64, place: Place, nodes: &[u32]) -> Result<(), JobError> {
        let number = tag.to_string();
        let group = raw.group(self.names.get(&(dimension, tag)).unwrap_or(&number))?;
        if place == Place::Nowhere {
            for n in nodes {
                push(&mut group.nodes, *n)?;
            }
        }
        group.add(place)
    }
}

pub fn read(bytes: &[u8], cx: &Context<'_>) -> Result<Raw, JobError> {
    let mut source = Source {
        scan: Scanner::new(bytes),
        binary: false,
        big: false,
    };
    source.scan.expect("$MeshFormat")?;
    let version = source.scan.word()?;
    let four = match version {
        b"4.1" => true,
        b"2" | b"2.0" | b"2.1" | b"2.2" => false,
        _ => {
            return bad(format!(
                "Gmsh format {} cannot be read; please save it as version 4.1 or 2.2",
                quoted(version)
            ));
        }
    };
    let binary = source.scan.number::<u32>()? == 1;
    if source.scan.number::<u32>()? != 8 {
        return source.scan.fail("only numbers of 8 bytes can be read");
    }
    source.scan.line();
    if binary {
        source.binary = true;
        source.big = source.scan.take(4)? == [0, 0, 0, 1];
    }
    source.scan.expect("$EndMeshFormat")?;

    let mut raw = Raw::default();
    let mut labels = Labels::default();
    let mut physical = Physical::default();
    let mut entities: BTreeMap<(i64, i64), Vec<i64>> = BTreeMap::new();
    while source.scan.peek().is_some() {
        cx.check_cancelled()?;
        let name = source.scan.line();
        match name {
            b"$PhysicalNames" => {
                let count: usize = source.scan.number()?;
                for _ in 0..count {
                    let key = (source.scan.number()?, source.scan.number()?);
                    let name = text(source.scan.line());
                    physical.names.insert(key, name.trim_matches('"').to_string());
                }
            }
            b"$Entities" if four => read_entities(&mut source, &mut entities)?,
            b"$PartitionedEntities" => return bad("meshes that Gmsh split into partitions cannot be read"),
            b"$Nodes" if four => read_nodes_4(&mut source, &mut raw, &mut labels, cx)?,
            b"$Nodes" => read_nodes_2(&mut source, &mut raw, &mut labels, cx)?,
            b"$Elements" if four => read_elements_4(&mut source, &mut raw, &labels, &physical, &entities, cx)?,
            b"$Elements" => read_elements_2(&mut source, &mut raw, &labels, &physical, cx)?,
            _ if name.starts_with(b"$") => {
                // A section that is not needed. It may be binary, so only its end is looked for.
                let end = [b"$End", &name[1..]].concat();
                match find(bytes, &end, source.scan.at) {
                    Some(at) => source.scan.at = at,
                    None => return bad(format!("the section {} has no end", quoted(name))),
                }
            }
            _ => {
                return source
                    .scan
                    .fail(format_args!("a section should begin here, not {}", quoted(name)));
            }
        }
        source.scan.expect(&format!("$End{}", text(&name[1..])))?;
    }
    Ok(raw)
}

fn read_entities(source: &mut Source, entities: &mut BTreeMap<(i64, i64), Vec<i64>>) -> Result<(), JobError> {
    let counts = [source.size()?, source.size()?, source.size()?, source.size()?];
    for (dimension, count) in counts.into_iter().enumerate() {
        for _ in 0..count {
            let tag = source.int()?;
            for _ in 0..if dimension == 0 { 3 } else { 6 } {
                source.double()?;
            }
            let mut tags = Vec::new();
            for _ in 0..source.size()? {
                // A minus only says that the group sees the surface from the other side.
                push(&mut tags, source.int()?.saturating_abs())?;
            }
            entities.insert((dimension as i64, tag), tags);
            if dimension > 0 {
                for _ in 0..source.size()? {
                    source.int()?;
                }
            }
        }
    }
    Ok(())
}

fn read_nodes_4(source: &mut Source, raw: &mut Raw, labels: &mut Labels, cx: &Context<'_>) -> Result<(), JobError> {
    let blocks = source.size()?;
    for _ in 0..3 {
        source.size()?;
    }
    for _ in 0..blocks {
        cx.check_cancelled()?;
        let dimension = source.int()?;
        source.int()?;
        let parameters = if source.int()? != 0 { dimension.clamp(0, 3) } else { 0 };
        let count = source.size()?;
        let first = raw.points.len();
        for i in 0..count {
            if (i as usize).is_multiple_of(CHUNK) {
                cx.check_cancelled()?;
            }
            labels.add(source.size()?, first + i as usize, "node")?;
        }
        for i in 0..count {
            if (i as usize).is_multiple_of(CHUNK) {
                cx.check_cancelled()?;
            }
            let point = [source.double()?, source.double()?, source.double()?];
            for _ in 0..parameters {
                source.double()?;
            }
            push(&mut raw.points, point)?;
        }
    }
    Ok(())
}

fn read_nodes_2(source: &mut Source, raw: &mut Raw, labels: &mut Labels, cx: &Context<'_>) -> Result<(), JobError> {
    let count: usize = source.scan.number()?;
    source.scan.line();
    let first = raw.points.len();
    for i in 0..count {
        if i % CHUNK == 0 {
            cx.check_cancelled()?;
        }
        labels.add(source.int()?.unsigned_abs(), first + i, "node")?;
        let point = [source.double()?, source.double()?, source.double()?];
        push(&mut raw.points, point)?;
    }
    Ok(())
}

fn read_elements_4(
    source: &mut Source,
    raw: &mut Raw,
    labels: &Labels,
    physical: &Physical,
    entities: &BTreeMap<(i64, i64), Vec<i64>>,
    cx: &Context<'_>,
) -> Result<(), JobError> {
    let blocks = source.size()?;
    for _ in 0..3 {
        source.size()?;
    }
    for _ in 0..blocks {
        cx.check_cancelled()?;
        let dimension = source.int()?;
        let entity = source.int()?;
        let element = element(source.int()?)?;
        let tags = entities.get(&(dimension, entity)).map_or(&[][..], |t| t);
        for i in 0..source.size()? {
            if (i as usize).is_multiple_of(CHUNK) {
                cx.check_cancelled()?;
            }
            source.size()?;
            let mut nodes = [0; 8];
            let nodes = &mut nodes[..element.nodes()];
            for n in nodes.iter_mut() {
                *n = labels.node(source.size()?)?;
            }
            let place = raw.add(element, nodes)?;
            for tag in tags {
                physical.put(raw, dimension, *tag, place, nodes)?;
            }
        }
    }
    Ok(())
}

fn read_elements_2(
    source: &mut Source,
    raw: &mut Raw,
    labels: &Labels,
    physical: &Physical,
    cx: &Context<'_>,
) -> Result<(), JobError> {
    let count: usize = source.scan.number()?;
    source.scan.line();
    // This version repeats a cell for each of its physical groups.
    let mut known: Table<[u32; 8]> = Table::default();
    let mut done = 0;
    while done < count {
        // In binary files elements of one type share a head; as text each has its own.
        let (kind, block, tags) = if source.binary {
            (source.int()?, source.int()?, source.int()?)
        } else {
            source.int()?;
            (source.int()?, 1, source.int()?)
        };
        let element = element(kind)?;
        if block < 1 {
            return bad(format!("a block of elements names {block} elements"));
        }
        for _ in 0..block {
            if done % CHUNK == 0 {
                cx.check_cancelled()?;
            }
            done += 1;
            if source.binary {
                source.int()?;
            }
            // The first tag is the physical group, 0 for none.
            let mut group = 0;
            for t in 0..tags {
                let tag = source.int()?;
                if t == 0 {
                    group = tag;
                }
            }
            let mut all = [u32::MAX; 8];
            let nodes = &mut all[..element.nodes()];
            for n in nodes.iter_mut() {
                *n = labels.node(source.int()?.unsigned_abs())?;
            }
            let (nodes, dimension) = (&all[..element.nodes()], dimension(element));
            let place = if let Element::Cell(_) = element {
                let new = raw.kinds.len() as u32;
                match number_of(&mut known, all, new)? {
                    n if n == new => raw.add(element, nodes)?,
                    n => Place::Cell(n),
                }
            } else {
                raw.add(element, nodes)?
            };
            if group != 0 {
                physical.put(raw, dimension, group, place, nodes)?;
            }
        }
    }
    Ok(())
}

fn dimension(element: Element) -> i64 {
    match element {
        Element::Cell(_) => 3,
        Element::Triangle | Element::Quadrilateral => 2,
        Element::Minor(n) => n as i64 - 1,
    }
}
