//! Nastran files (`.bdf`): grid points and solid and shell elements, in fields of 8 or 16 characters or with commas.

use super::{Element, Listed, Raw, quadratic, real};
use crate::memory::{CHUNK, push};
use crate::scan::{Scanner, at_line, bad, number, quoted, starts_with, usable};
use std::borrow::Cow;
use topo_core::discretization::CellKind::*;
use topo_core::job::{Context, JobError};

/// The start of the bulk data; a file without a head begins with them.
fn bulk(bytes: &[u8]) -> usize {
    let mut scan = Scanner::new(bytes);
    while scan.rest() > 0 {
        let line = scan.line();
        if starts_with(line, "BEGIN") && line.to_ascii_uppercase().ends_with(b"BULK") {
            return scan.at;
        }
    }
    0
}

/// Tabs lead to the next multiple of 8, where the fields begin.
fn without_tabs(bytes: &[u8]) -> Result<Cow<'_, [u8]>, JobError> {
    if !bytes.contains(&b'\t') {
        return Ok(Cow::Borrowed(bytes));
    }
    let mut out = Vec::new();
    let mut column = 0;
    for b in bytes {
        match b {
            b'\t' => {
                for _ in 0..8 - column % 8 {
                    push(&mut out, b' ')?;
                }
                column += 8 - column % 8;
            }
            _ => {
                push(&mut out, *b)?;
                column = if *b == b'\n' { 0 } else { column + 1 };
            }
        }
    }
    Ok(Cow::Owned(out))
}

/// Adds the fields of a line behind its first one: always eight, or four of double width.
fn fields<'a>(line: &'a [u8], wide: bool, out: &mut Vec<&'a [u8]>) -> Result<(), JobError> {
    let count = if wide { 4 } else { 8 };
    if line.contains(&b',') {
        let mut parts = line.split(|b| *b == b',').skip(1);
        for _ in 0..count {
            push(out, parts.next().unwrap_or_default().trim_ascii())?;
        }
    } else {
        let width = 64 / count;
        for i in 0..count {
            let start = (8 + i * width).min(line.len());
            push(out, line[start..(start + width).min(line.len())].trim_ascii())?;
        }
    }
    Ok(())
}

pub fn read(bytes: &[u8], cx: &Context<'_>) -> Result<Raw, JobError> {
    let bytes = &*without_tabs(bytes)?;
    let mut at = bulk(bytes);
    let mut raw = Raw::default();
    let mut listed = Listed::default();
    let mut card: Vec<&[u8]> = Vec::new();
    let mut lines = 0;
    while at < bytes.len() {
        if lines % CHUNK == 0 {
            cx.check_cancelled()?;
        }
        lines += 1;
        let here = at;
        let (line, next) = line(bytes, at);
        at = next;
        if line.is_empty() {
            continue;
        }
        let head = head(line);
        if head.eq_ignore_ascii_case(b"ENDDATA") {
            break;
        }
        card.clear();
        fields(line, head.ends_with(b"*"), &mut card)?;
        // Lines that begin with nothing, + or * belong to the card before.
        while at < bytes.len() {
            let (more, next) = self::line(bytes, at);
            let head = self::head(more);
            if !(more.is_empty() || matches!(head.first(), None | Some(b'+' | b'*'))) {
                break;
            }
            at = next;
            if !more.is_empty() {
                fields(more, head.starts_with(b"*"), &mut card)?;
            }
        }
        let name = head.strip_suffix(b"*").unwrap_or(head).to_ascii_uppercase();
        read_card(&name, &card, &mut raw, &mut listed).map_err(|e| at_line(bytes, here, e))?;
    }
    let places = listed.add_to(&mut raw, cx)?;
    for (label, property) in listed.properties() {
        if let Some(place) = places.get(label) {
            raw.group(&format!("property {property}"))?.add(place)?;
        }
    }
    Ok(raw)
}

fn line(bytes: &[u8], at: usize) -> (&[u8], usize) {
    let rest = &bytes[at..];
    let end = rest.iter().position(|b| *b == b'\n').unwrap_or(rest.len());
    let line = &rest[..end];
    let line = &line[..line.iter().position(|b| *b == b'$').unwrap_or(line.len())];
    (line.trim_ascii_end(), at + (end + 1).min(rest.len()))
}

fn head(line: &[u8]) -> &[u8] {
    let end = line.iter().position(|b| *b == b',').unwrap_or(line.len().min(8));
    line[..end].trim_ascii()
}

fn read_card(name: &[u8], card: &[&[u8]], raw: &mut Raw, listed: &mut Listed) -> Result<(), JobError> {
    let field = |i: usize| card.get(i).copied().unwrap_or_default();
    let whole = |i: usize| match number::<u32>(field(i)) {
        Some(n) => Ok(n),
        None => bad(format!(
            "field {} of {} should be a number, not {}",
            i + 2,
            quoted(name),
            quoted(field(i))
        )),
    };
    let element = match name {
        b"GRID" => {
            let label = whole(0)?;
            if !matches!(field(1), b"" | b"0") {
                return bad(format!(
                    "node {label} uses a coordinate system of its own, which cannot be read"
                ));
            }
            let mut point = [0.0; 3];
            for (d, x) in point.iter_mut().enumerate() {
                let field = field(2 + d);
                if !field.is_empty() {
                    *x = match real(field).filter(|x| usable(*x)) {
                        Some(x) => x,
                        None => return bad(format!("{} is not a usable coordinate", quoted(field))),
                    };
                }
            }
            listed.labels.add(u64::from(label), raw.points.len(), "node")?;
            return push(&mut raw.points, point);
        }
        b"GRDSET" if !matches!(field(1), b"" | b"0") => {
            return bad("the nodes use a coordinate system of their own, which cannot be read");
        }
        b"INCLUDE" => return bad("the mesh is spread over several files (INCLUDE); please export it as one"),
        b"CTETRA" => Element::Cell(Tetrahedron),
        b"CPYRAM" | b"CPYRA" => Element::Cell(Pyramid),
        b"CPENTA" => Element::Cell(Prism),
        b"CHEXA" => Element::Cell(Hexahedron),
        b"CTRIA3" | b"CTRIAR" => Element::Triangle,
        b"CQUAD4" | b"CQUADR" => Element::Quadrilateral,
        _ => return Ok(()),
    };
    let label = whole(0)?;
    // The number of the element stands for a property that is not given.
    let property = if field(1).is_empty() { label } else { whole(1)? };
    let count = element.nodes();
    if matches!(element, Element::Cell(_)) && card.iter().skip(2 + count).any(|f| !f.is_empty()) {
        return quadratic(format_args!("element {label}"));
    }
    let mut nodes = [0; 8];
    for (i, n) in nodes[..count].iter_mut().enumerate() {
        *n = whole(2 + i)?;
    }
    listed.add(element, label, &nodes[..count], property)
}
