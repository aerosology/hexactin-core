//! Abaqus and CalculiX files (`.inp`): nodes, elements, sets and surfaces. Everything else is skipped.

use super::{Element, Labels, Listed, Place, Raw, quadratic, real};
use crate::memory::{CHUNK, push};
use crate::scan::{Scanner, at_line, bad, number, quoted, starts_with, text, usable};
use std::collections::{BTreeMap, HashMap};
use topo_core::discretization::CellKind::*;
use topo_core::job::{Context, JobError};

/// As written: numbers, ranges and names of other sets.
enum Item {
    One(u32),
    Range(u32, u32, u32),
    Set(String),
}

/// An element or a set, and the side, counted from 1.
type Target = (Item, Option<usize>);

#[derive(Default)]
struct Set {
    name: String,
    /// Made by a program for itself; it serves surfaces, but is not shown.
    internal: bool,
    items: Vec<Item>,
}

/// By their names in capitals, as case does not matter.
#[derive(Default)]
struct Sets(BTreeMap<String, Set>);

impl Sets {
    fn get(&mut self, name: &str) -> &mut Set {
        self.0.entry(name.to_uppercase()).or_insert_with(|| Set {
            name: name.to_string(),
            ..Set::default()
        })
    }

    /// Calls `visit` with all numbers of a set, also those of the sets it names. It may name what is not there; Abaqus
    /// only warns of it. `there` are the numbers in the file.
    fn visit(
        &self,
        name: &str,
        there: &Labels,
        cx: &Context<'_>,
        visit: &mut dyn FnMut(u32) -> Result<(), JobError>,
    ) -> Result<(), JobError> {
        let mut count = 0;
        let mut visit = |n: u32| {
            count += 1;
            if count % CHUNK == 0 {
                cx.check_cancelled()?;
            }
            visit(n)
        };
        let mut waiting = vec![name.to_uppercase()];
        let mut seen = Vec::new();
        while let Some(name) = waiting.pop() {
            if seen.contains(&name) {
                continue;
            }
            for item in self.0.get(&name).map_or(&[][..], |s| &s.items) {
                match item {
                    Item::One(n) => visit(*n)?,
                    Item::Range(first, last, step) if (last.saturating_sub(*first) / step) as usize > there.len() => {
                        for n in there.all() {
                            let n = n as u32;
                            if (*first..=*last).contains(&n) && (n - first).is_multiple_of(*step) {
                                visit(n)?;
                            }
                        }
                    }
                    Item::Range(first, last, step) => {
                        for n in (*first..=*last).step_by(*step as usize) {
                            visit(n)?;
                        }
                    }
                    Item::Set(other) => waiting.push(other.to_uppercase()),
                }
            }
            seen.push(name);
        }
        Ok(())
    }
}

enum Block {
    Skip,
    Nodes(Option<String>),
    Elements(Element, Option<String>),
    /// Whether it is a set of nodes, its name, and whether its lines are ranges.
    Set(bool, String, bool),
    Surface(String),
}

/// The element behind a type such as C3D8R; none if it has no volume and no area.
fn element(name: &str) -> Result<Option<Element>, JobError> {
    let digits = |s: &str| -> Option<u32> {
        let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
        s[..end].parse().ok()
    };
    for family in ["C3D", "DC3D", "F3D", "AC3D", "SC"] {
        if let Some(n) = name.strip_prefix(family).and_then(digits) {
            return Ok(Some(Element::Cell(match n {
                4 => Tetrahedron,
                5 => Pyramid,
                6 => Prism,
                8 => Hexahedron,
                _ => return quadratic(name),
            })));
        }
    }
    for family in ["STRI", "S", "CPS", "CPE", "CPEG", "CAX", "M3D", "SFM3D", "R3D", "DS"] {
        match name.strip_prefix(family).and_then(digits) {
            Some(3) => return Ok(Some(Element::Triangle)),
            Some(4) => return Ok(Some(Element::Quadrilateral)),
            _ => {}
        }
    }
    Ok(None)
}

pub fn read(bytes: &[u8], cx: &Context<'_>) -> Result<Raw, JobError> {
    let mut scan = Scanner::new(bytes);
    let mut raw = Raw::default();
    let mut listed = Listed::default();
    let (mut node_sets, mut element_sets) = (Sets::default(), Sets::default());
    let mut surfaces: Vec<(String, Vec<Target>)> = Vec::new();
    let mut block = Block::Skip;
    // An element may go on in the next line.
    let mut open: Vec<u32> = Vec::new();
    let mut lines = 0;
    // Parts and instances without elements, such as a rigid tool with its reference point, in capitals.
    let (mut bare_parts, mut bare_instances) = (Vec::new(), Vec::new());
    let mut instances = 0;
    let mut assembly = false;
    // Whether numbers mean nodes and elements of the assembly itself, such as reference points. They are not in the
    // mesh.
    let mut own_numbers = false;
    while scan.rest() > 0 {
        if lines % CHUNK == 0 {
            cx.check_cancelled()?;
        }
        lines += 1;
        let before = scan.at;
        let line = scan.line();
        // Errors name the line they come from.
        let fail = |what: String| Scanner { bytes, at: before }.fail(what);
        if line.is_empty() || line.starts_with(b"**") {
            continue;
        }
        if line[0] == b'*' {
            if !open.is_empty() {
                return fail(format!("element {} is not complete", open[0]));
            }
            let mut whole = text(line);
            while whole.ends_with(',') && scan.rest() > 0 {
                whole += &text(scan.line());
            }
            let (name, options) = options(&whole);
            let named = |key: &str| options.get(key).map(|v| v.to_uppercase());
            match name.as_str() {
                "*PART" => {
                    if let Some(end) = end_without_elements(&scan, cx)? {
                        bare_parts.extend(named("NAME"));
                        scan.at = end;
                    }
                }
                "*INSTANCE" => {
                    assembly = false;
                    // The mesh is in the part or here.
                    let bare = named("PART").is_some_and(|p| bare_parts.contains(&p));
                    match end_without_elements(&scan, cx)? {
                        Some(end) if bare => {
                            bare_instances.extend(named("NAME"));
                            scan.at = end;
                        }
                        _ => instances += 1,
                    }
                    if instances > 1 {
                        return fail(
                            "the file puts several parts together (*INSTANCE); please export the mesh of one".into(),
                        );
                    }
                }
                "*ASSEMBLY" | "*END INSTANCE" => assembly = true,
                "*END ASSEMBLY" => assembly = false,
                _ => {}
            }
            own_numbers = assembly && instances > 0 && !options.contains_key("INSTANCE");
            block = match name.as_str() {
                "*NODE" | "*ELEMENT" if own_numbers => Block::Skip,
                "*NSET" | "*ELSET" if own_numbers && options.contains_key("GENERATE") => Block::Skip,
                "*NSET" | "*ELSET" if named("INSTANCE").is_some_and(|i| bare_instances.contains(&i)) => Block::Skip,
                _ => keyword(&name, &options, &mut node_sets, &mut element_sets)
                    .map_err(|e| at_line(bytes, before, e))?,
            };
            if let Block::Surface(name) = &block {
                surfaces.push((name.clone(), Vec::new()));
            }
            continue;
        }
        let mut fields = line.split(|b| *b == b',').map(<[u8]>::trim_ascii);
        let whole = |field: &[u8]| number::<u32>(field);
        match &block {
            Block::Skip => {}
            Block::Nodes(set) => {
                let Some(label) = fields.next().and_then(whole) else {
                    return fail("a node should begin with its number".into());
                };
                let mut point = [0.0; 3];
                for x in &mut point {
                    let field = fields.next().unwrap_or_default();
                    if !field.is_empty() {
                        *x = match real(field).filter(|x| usable(*x)) {
                            Some(x) => x,
                            None => return fail(format!("{} is not a usable coordinate", quoted(field))),
                        };
                    }
                }
                listed.labels.add(u64::from(label), raw.points.len(), "node")?;
                push(&mut raw.points, point)?;
                if let Some(set) = set {
                    push(&mut node_sets.get(set).items, Item::One(label))?;
                }
            }
            Block::Elements(element, set) => {
                for field in fields.filter(|f| !f.is_empty()) {
                    match whole(field) {
                        Some(n) => push(&mut open, n)?,
                        None => return fail(format!("{} is not the number of a node", quoted(field))),
                    }
                }
                if open.len() > element.nodes() {
                    if open.len() > element.nodes() + 1 {
                        return fail(format!("element {} has too many nodes", open[0]));
                    }
                    if let Some(set) = set {
                        push(&mut element_sets.get(set).items, Item::One(open[0]))?;
                    }
                    listed.add(*element, open[0], &open[1..], 0)?;
                    open.clear();
                }
            }
            Block::Set(of_nodes, name, true) => {
                let [first, last, step] = [0; 3].map(|_| fields.next().and_then(whole));
                let (Some(first), Some(last)) = (first, last) else {
                    return fail("a range needs its first and last number".into());
                };
                let sets = if *of_nodes { &mut node_sets } else { &mut element_sets };
                push(
                    &mut sets.get(name).items,
                    Item::Range(first, last, step.unwrap_or(1).max(1)),
                )?;
            }
            Block::Set(of_nodes, name, false) => {
                let sets = if *of_nodes { &mut node_sets } else { &mut element_sets };
                for field in fields.filter(|f| !f.is_empty()) {
                    let instance = field
                        .iter()
                        .position(|b| *b == b'.')
                        .map(|dot| text(&field[..dot]).to_uppercase());
                    let of_mesh = match instance {
                        Some(instance) => !bare_instances.contains(&instance),
                        None => !own_numbers || whole(field).is_none(),
                    };
                    if of_mesh {
                        push(&mut sets.get(name).items, item(field))?;
                    }
                }
            }
            Block::Surface(_) => {
                let target = fields.next().map(item);
                let side = fields.next().unwrap_or_default();
                let side = side
                    .strip_prefix(b"S")
                    .or(side.strip_prefix(b"s"))
                    .and_then(number::<usize>);
                if let (Some(target), Some((_, list))) = (target, surfaces.last_mut()) {
                    push(list, (target, side))?;
                }
            }
        }
    }
    if !open.is_empty() {
        return bad(format!("the file is cut off: element {} is not complete", open[0]));
    }

    let places = listed.add_to(&mut raw, cx)?;
    let place = |label: u32| places.get(label);
    for (sets, of_nodes) in [(&element_sets, false), (&node_sets, true)] {
        let there = if of_nodes { &listed.labels } else { &places.labels };
        for (key, set) in sets.0.iter().filter(|(_, s)| !s.internal) {
            cx.check_cancelled()?;
            let group = raw.group(&set.name)?;
            sets.visit(key, there, cx, &mut |label| {
                if of_nodes {
                    listed
                        .labels
                        .get(u64::from(label))
                        .map_or(Ok(()), |n| push(&mut group.nodes, n))
                } else {
                    place(label).map_or(Ok(()), |p| group.add(p))
                }
            })?;
        }
    }
    for (name, targets) in surfaces {
        for (target, side) in targets {
            cx.check_cancelled()?;
            let mut members = Vec::new();
            match target {
                Item::Set(set) => {
                    element_sets.visit(&set, &places.labels, cx, &mut |label| push(&mut members, label))?
                }
                Item::One(label) => members.push(label),
                Item::Range(..) => {}
            }
            for place in members.into_iter().filter_map(place) {
                let place = match (place, side) {
                    (Place::Cell(cell), Some(side)) => match side.checked_sub(1) {
                        Some(side) => raw.add_side(cell, side)?.map_or(Place::Nowhere, Place::Side),
                        None => Place::Nowhere,
                    },
                    (Place::Cell(_), None) => Place::Nowhere,
                    (other, _) => other,
                };
                raw.group(&name)?.add(place)?;
            }
        }
    }
    Ok(raw)
}

/// A number or a name; both may have the name of a part before a point.
fn item(field: &[u8]) -> Item {
    let own = field.rsplit(|b| *b == b'.').next().unwrap_or(field);
    match number(own) {
        Some(n) => Item::One(n),
        None => Item::Set(text(own).trim_matches('"').to_string()),
    }
}

/// If the part or instance that begins before `scan` has no elements, the place where it ends.
fn end_without_elements(scan: &Scanner, cx: &Context<'_>) -> Result<Option<usize>, JobError> {
    let mut scan = Scanner { ..*scan };
    for lines in 0.. {
        if lines % CHUNK == 0 {
            cx.check_cancelled()?;
        }
        let at = scan.at;
        let line = scan.line();
        if starts_with(line, "*ELEMENT") {
            return Ok(None);
        }
        let ends = ["*END", "*PART", "*ASSEMBLY", "*INSTANCE"];
        if scan.rest() == 0 || ends.iter().any(|end| starts_with(line, end)) {
            return Ok(Some(at));
        }
    }
    Ok(None)
}

fn options(line: &str) -> (String, HashMap<String, String>) {
    let mut parts = line.split(',').map(str::trim);
    let name = parts.next().unwrap_or_default().to_uppercase();
    let options = parts
        .map(|option| {
            let (key, value) = option.split_once('=').unwrap_or((option, ""));
            (key.trim().to_uppercase(), value.trim().trim_matches('"').to_string())
        })
        .collect();
    (name, options)
}

fn keyword(
    name: &str,
    options: &HashMap<String, String>,
    node_sets: &mut Sets,
    element_sets: &mut Sets,
) -> Result<Block, JobError> {
    let option = |key: &str| options.get(key).filter(|v| !v.is_empty()).cloned();
    let needed = |key: &str| option(key).map_or_else(|| bad(format!("{name} needs {key}=")), Ok);
    Ok(match name {
        "*INCLUDE" => return bad("the mesh is spread over several files (*INCLUDE); please export it as one"),
        "*NODE" | "*ELEMENT" if options.contains_key("INPUT") => {
            return bad("the mesh is spread over several files (INPUT=); please export it as one");
        }
        "*NGEN" | "*NFILL" | "*NCOPY" | "*NMAP" | "*ELGEN" | "*ELCOPY" | "*SYSTEM" => {
            return bad(format!(
                "{name} is not understood; please export the mesh with all nodes and elements"
            ));
        }
        "*NODE" => match option("SYSTEM") {
            Some(system) if !system.eq_ignore_ascii_case("R") => {
                return bad("only rectangular coordinates can be read");
            }
            _ => Block::Nodes(option("NSET")),
        },
        "*ELEMENT" => match element(&needed("TYPE")?.to_uppercase())? {
            Some(element) => Block::Elements(element, option("ELSET")),
            None => Block::Skip,
        },
        "*NSET" | "*ELSET" => {
            let of_nodes = name == "*NSET";
            let set = needed(&name[1..])?;
            let sets = if of_nodes { node_sets } else { element_sets };
            sets.get(&set).internal |= options.contains_key("INTERNAL");
            Block::Set(of_nodes, set, options.contains_key("GENERATE"))
        }
        "*SURFACE" if option("TYPE").is_none_or(|t| t.eq_ignore_ascii_case("ELEMENT")) => {
            Block::Surface(needed("NAME")?)
        }
        _ => Block::Skip,
    })
}
