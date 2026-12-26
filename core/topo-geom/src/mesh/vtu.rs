//! VTK files in XML (`.vtu`): text, base64 and appended data, also compressed with zlib.

use super::Raw;
use super::vtk::{Cells, add_groups};
use crate::memory::{push, room_for};
use crate::scan::{Scanner, Type, bad, find, index, points, quoted, text};
use miniz_oxide::inflate::{TINFLStatus, decompress_slice_iter_to_slice};
use topo_core::job::{Context, JobError, try_vec};

/// A tag with its attributes; the text behind it begins at `end`.
struct Tag<'a> {
    name: &'a [u8],
    attributes: &'a [u8],
    end: usize,
}

impl<'a> Tag<'a> {
    fn next(bytes: &'a [u8], from: usize) -> Option<Self> {
        let mut at = find(bytes, b"<", from)?;
        while bytes[at..].starts_with(b"<!--") {
            at = find(bytes, b"<", find(bytes, b"-->", at)?)?;
        }
        let close = find(bytes, b">", at)?;
        let inside = &bytes[at + 1..close];
        let split = inside.iter().position(u8::is_ascii_whitespace).unwrap_or(inside.len());
        Some(Self {
            name: &inside[..split],
            attributes: &inside[split..],
            end: close + 1,
        })
    }

    fn get(&self, name: &str) -> Option<&'a [u8]> {
        let mut at = 0;
        loop {
            at = find(self.attributes, name.as_bytes(), at)?;
            let before = at.checked_sub(1).map(|i| self.attributes[i]);
            at += name.len();
            let rest = self.attributes[at..].trim_ascii_start();
            if let (Some(b' ' | b'\n' | b'\r' | b'\t'), Some(value)) = (before, rest.strip_prefix(b"=")) {
                let value = value.trim_ascii_start();
                let quote = *value.first()?;
                let end = value[1..].iter().position(|b| *b == quote)?;
                return Some(&value[1..=end]);
            }
        }
    }

    fn number(&self, name: &str) -> Result<usize, JobError> {
        match self.get(name).and_then(crate::scan::number) {
            Some(n) => Ok(n),
            None => bad(format!("{} lacks the number {name}", quoted(self.name))),
        }
    }
}

struct Coding<'a> {
    big: bool,
    /// Of the lengths before each block of data.
    header: Type,
    compressed: bool,
    /// The data at the end of the file and whether they are base64.
    appended: Option<(&'a [u8], bool)>,
}

/// Decodes until there are `len` bytes. Several texts may follow each other, each with its own padding.
fn base64(text: &[u8], len: usize) -> Result<Vec<u8>, JobError> {
    let mut out = Vec::new();
    let (mut bits, mut have) = (0u32, 0);
    for c in text {
        if out.len() >= len {
            break;
        }
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                (bits, have) = (0, 0);
                continue;
            }
            c if c.is_ascii_whitespace() => continue,
            _ => return bad("the file has letters in its data that do not belong there"),
        };
        bits = bits << 6 | u32::from(value);
        have += 6;
        if have >= 8 {
            have -= 8;
            push(&mut out, (bits >> have) as u8)?;
        }
    }
    out.truncate(len);
    Ok(out)
}

impl Coding<'_> {
    fn array(&self, bytes: &[u8], tag: &Tag, most: usize) -> Result<Vec<f64>, JobError> {
        let kind = tag.get("type").unwrap_or_default();
        let kind = match kind {
            b"Int8" => Type::I8,
            b"UInt8" => Type::U8,
            b"Int16" => Type::I16,
            b"UInt16" => Type::U16,
            b"Int32" => Type::I32,
            b"UInt32" => Type::U32,
            b"Int64" => Type::I64,
            b"UInt64" => Type::U64,
            b"Float32" => Type::F32,
            b"Float64" => Type::F64,
            _ => return bad(format!("numbers of type {} cannot be read", quoted(kind))),
        };
        let limit = most.saturating_mul(kind.size());
        let format = tag.get("format").unwrap_or(b"ascii");
        if format == b"appended" {
            let offset = tag.number("offset")?;
            let Some((data, coded)) = self.appended else {
                return bad("the file names appended data, but has none");
            };
            let Some(data) = data.get(offset..) else {
                return bad("an array begins behind the end of the file");
            };
            return kind.read_all(&self.unpack(data, coded, limit)?, self.big);
        }
        let end = find(bytes, b"<", tag.end).unwrap_or(bytes.len());
        let inside = &bytes[tag.end..end];
        if format == b"binary" {
            return kind.read_all(&self.unpack(inside, true, limit)?, self.big);
        }
        let mut scan = Scanner {
            bytes: &bytes[..end],
            at: tag.end,
        };
        let mut out = Vec::new();
        while scan.peek().is_some() {
            push(&mut out, scan.number()?)?;
        }
        Ok(out)
    }

    /// The bytes of one array: its length or, compressed, the lengths of its blocks come first. More than `limit` bytes
    /// are refused before they are unpacked: a small file can hold gigabytes of zeros.
    fn unpack(&self, data: &[u8], coded: bool, limit: usize) -> Result<Vec<u8>, JobError> {
        let first = |len: usize| -> Result<Vec<u8>, JobError> {
            let got = if coded {
                base64(data, len)?
            } else {
                copy(&data[..len.min(data.len())])?
            };
            if got.len() < len {
                bad("the data of an array are cut off")
            } else {
                Ok(got)
            }
        };
        let word = self.header.size();
        let lengths = |bytes: &[u8]| -> Result<Vec<usize>, JobError> {
            let all = self.header.read_all(bytes, self.big)?;
            let all: Option<Vec<usize>> = all.into_iter().map(index).collect();
            all.map_or_else(|| bad("the length of an array cannot be"), Ok)
        };
        let blocks = lengths(&first(word)?)?[0];
        let too_long = || bad("an array is longer than the points and cells of the file need");
        if !self.compressed {
            return Ok(first(word + blocks)?.split_off(word));
        }
        if blocks == 0 {
            return Ok(Vec::new());
        }
        // Number of blocks, their length, that of the last one if it differs, then the compressed lengths.
        let Some(head) = blocks.checked_add(3).and_then(|n| n.checked_mul(word)) else {
            return bad("the length of an array cannot be");
        };
        let sizes = lengths(&first(head)?)?;
        let total = sizes[3..].iter().try_fold(head, |sum, n| sum.checked_add(*n));
        let Some(total) = total else {
            return bad("the length of an array cannot be");
        };
        let packed = first(total)?;
        let (mut at, mut out) = (head, Vec::new());
        for size in &sizes[3..] {
            // Zlib shrinks by a factor of 1032 at most.
            let room = sizes[1].min(size.saturating_mul(1100));
            let mut block = try_vec(0, room.min(limit - out.len() + 1))?;
            let input = std::iter::once(&packed[at..at + size]);
            match decompress_slice_iter_to_slice(&mut block, input, true, false) {
                Ok(len) if len <= limit - out.len() => {
                    out.try_reserve(len).map_err(|_| JobError::OutOfMemory { bytes: len })?;
                    out.extend_from_slice(&block[..len]);
                }
                Ok(_) | Err(TINFLStatus::HasMoreOutput) => return too_long(),
                Err(_) => return bad("the compressed data of an array are damaged"),
            }
            at += size;
        }
        Ok(out)
    }
}

fn copy(bytes: &[u8]) -> Result<Vec<u8>, JobError> {
    let mut out = room_for(bytes.len())?;
    out.extend_from_slice(bytes);
    Ok(out)
}

pub fn read(bytes: &[u8], cx: &Context<'_>) -> Result<Raw, JobError> {
    let mut at = 0;
    let file = loop {
        match Tag::next(bytes, at) {
            Some(tag) if tag.name == b"VTKFile" => break tag,
            Some(tag) => at = tag.end,
            None => return bad("the XML file is not a VTK file"),
        }
    };
    let kind = file.get("type").unwrap_or_default();
    if kind != b"UnstructuredGrid" {
        return bad(format!(
            "the VTK file holds {}; only UnstructuredGrid is a mesh of cells",
            quoted(kind)
        ));
    }
    let compressor = file.get("compressor");
    if let Some(name) = compressor.filter(|c| *c != b"vtkZLibDataCompressor") {
        return bad(format!(
            "data compressed with {} cannot be read; please use zlib or none",
            text(name)
        ));
    }
    let mut coding = Coding {
        big: file.get("byte_order") == Some(b"BigEndian"),
        header: if file.get("header_type") == Some(b"UInt64") {
            Type::U64
        } else {
            Type::U32
        },
        compressed: compressor.is_some(),
        appended: None,
    };
    // Raw data may hold anything, so the tags end where they begin.
    let mut end = bytes.len();
    if let Some(start) = find(bytes, b"<AppendedData", file.end) {
        end = start;
        if let Some(tag) = Tag::next(bytes, start) {
            match find(bytes, b"_", tag.end) {
                Some(data) => coding.appended = Some((&bytes[data + 1..], tag.get("encoding") == Some(b"base64"))),
                None => return bad("the appended data are missing"),
            }
        }
    }

    let tags = &bytes[..end];
    let mut raw = Raw::default();
    let mut at = file.end;
    // The part of the file the tags are in, and what was read of the current piece.
    let mut section: &[u8] = b"";
    let mut cells = Cells::default();
    let mut arrays: Vec<(String, Vec<f64>)> = Vec::new();
    let mut connectivity = None;
    let mut first = 0;
    let mut wanted = (0, 0);
    let mut open = false;
    while let Some(tag) = Tag::next(tags, at) {
        cx.check_cancelled()?;
        at = tag.end;
        match tag.name {
            b"Piece" => {
                if open {
                    return bad("the file is damaged: a piece of the mesh begins inside another");
                }
                first = raw.points.len();
                wanted = (tag.number("NumberOfPoints")?, tag.number("NumberOfCells")?);
                // An empty piece may be a single tag.
                open = wanted != (0, 0) || !tag.attributes.ends_with(b"/");
                arrays.clear();
            }
            b"Points" | b"Cells" | b"CellData" | b"PointData" => section = tag.name,
            b"/Points" | b"/Cells" | b"/CellData" | b"/PointData" => {
                section = b"";
                // The ends of the cells tell how many nodes there are; they may come after the nodes.
                if let Some(tag) = connectivity.take() {
                    let most = cells.ends.last().and_then(|end| index(*end)).unwrap_or(0);
                    cells.nodes = coding.array(tags, &tag, most)?;
                }
            }
            b"DataArray" => {
                let name = tag.get("Name").unwrap_or_default();
                match section {
                    b"Points" => {
                        for p in points(&coding.array(tags, &tag, wanted.0.saturating_mul(3))?)? {
                            push(&mut raw.points, p)?;
                        }
                    }
                    b"Cells" => match name {
                        b"connectivity" => connectivity = Some(tag),
                        b"offsets" => cells.ends = coding.array(tags, &tag, wanted.1)?,
                        b"types" => cells.types = coding.array(tags, &tag, wanted.1)?,
                        _ => {}
                    },
                    b"CellData" => {
                        let components = tag.get("NumberOfComponents").unwrap_or(b"1");
                        let whole = tag.get("type").is_some_and(|t| find(t, b"Int", 0).is_some());
                        if whole && components == b"1" {
                            push(&mut arrays, (text(name), coding.array(tags, &tag, wanted.1)?))?;
                        }
                    }
                    _ => {}
                }
            }
            b"/Piece" => {
                open = false;
                let found = (raw.points.len() - first, cells.types.len());
                if found != wanted {
                    return bad(format!(
                        "the file names {} points and {} cells, but holds {} and {}",
                        wanted.0, wanted.1, found.0, found.1
                    ));
                }
                let places = cells.add_to(&mut raw, first, cx)?;
                for (name, values) in &arrays {
                    add_groups(&mut raw, name, values, &places)?;
                }
                cells = Cells::default();
            }
            _ => {}
        }
    }
    if open || find(bytes, b"</VTKFile", file.end).is_none() {
        return bad("the file is cut off");
    }
    Ok(raw)
}
