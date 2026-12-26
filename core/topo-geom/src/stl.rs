//! STL files, binary and text. The normals in the file are ignored: they follow from the corners and are often wrong.

use crate::scan::{Scanner, bad, starts_with, usable};
use crate::vector::Vec3;
use crate::weld::Welder;
use topo_core::job::JobError;

const HEADER: usize = 84;
const RECORD: usize = 50;
const TRIANGLES_PER_STEP: usize = 100_000;

/// None if the file is too short to name one.
fn named_count(bytes: &[u8]) -> Option<usize> {
    let count = bytes.get(80..HEADER)?;
    Some(u32::from_le_bytes([count[0], count[1], count[2], count[3]]) as usize)
}

/// Whether the length fits the number of triangles. A binary file may begin with "solid", too.
pub fn is_binary(bytes: &[u8]) -> bool {
    named_count(bytes).is_some_and(|n| RECORD.checked_mul(n) == Some(bytes.len() - HEADER))
}

pub fn is_text(bytes: &[u8]) -> bool {
    let bytes = bytes.trim_ascii_start();
    let start = &bytes[..bytes.len().min(1024)];
    starts_with(bytes, "solid") && !start.contains(&0)
}

pub fn damaged(bytes: &[u8]) -> String {
    match named_count(bytes) {
        None => format!("the STL file is cut off: it has only {} bytes", bytes.len()),
        Some(0) => "the STL file names 0 triangles".into(),
        Some(n) => format!(
            "the STL file is damaged: it names {n} triangles, but its length fits {:.1}",
            (bytes.len() - HEADER) as f64 / RECORD as f64
        ),
    }
}

pub struct Reader {
    text: bool,
    at: usize,
    pub welder: Welder,
}

impl Reader {
    pub fn new(bytes: &[u8]) -> Result<Self, JobError> {
        let text = !is_binary(bytes);
        let mut welder = Welder::default();
        if !text {
            welder.reserve((bytes.len() - HEADER) / RECORD)?;
        }
        Ok(Self {
            text,
            at: if text { 0 } else { HEADER },
            welder,
        })
    }

    pub fn fraction(&self, bytes: &[u8]) -> f64 {
        self.at as f64 / bytes.len() as f64
    }

    pub fn step(&mut self, bytes: &[u8]) -> Result<bool, JobError> {
        if self.text {
            self.step_text(bytes)
        } else {
            self.step_binary(bytes)
        }
    }

    fn step_binary(&mut self, bytes: &[u8]) -> Result<bool, JobError> {
        let end = bytes.len().min(self.at + RECORD * TRIANGLES_PER_STEP);
        for record in bytes[self.at..end].as_chunks::<RECORD>().0 {
            let mut corners: [Vec3; 3] = [[0.0; 3]; 3];
            for (x, b) in corners.as_flattened_mut().iter_mut().zip(record[12..48].as_chunks().0) {
                *x = f64::from(f32::from_le_bytes(*b));
            }
            if !corners.as_flattened().iter().all(|x| usable(*x)) {
                let n = self.welder.len() + 1;
                return bad(format!("triangle {n} has a coordinate that is not a usable number"));
            }
            self.welder.add(corners)?;
        }
        self.at = end;
        Ok(end == bytes.len())
    }

    fn step_text(&mut self, bytes: &[u8]) -> Result<bool, JobError> {
        let mut scan = Scanner { bytes, at: self.at };
        if self.at == 0 {
            scan.expect("solid")?;
            scan.line();
        }
        let last = self.welder.len() + TRIANGLES_PER_STEP;
        while self.welder.len() < last {
            if scan.peek().is_some_and(|w| w.eq_ignore_ascii_case(b"endsolid")) {
                scan.line();
                if scan.peek().is_none() {
                    self.at = bytes.len();
                    return Ok(true);
                }
                scan.expect("solid")?;
                scan.line();
                continue;
            }
            scan.expect("facet")?;
            scan.expect("normal")?;
            for _ in 0..3 {
                scan.word()?;
            }
            scan.expect("outer")?;
            scan.expect("loop")?;
            let mut corners = [[0.0; 3]; 3];
            for corner in &mut corners {
                scan.expect("vertex")?;
                for x in corner {
                    *x = scan.coordinate()?;
                }
            }
            scan.expect("endloop")?;
            scan.expect("endfacet")?;
            self.welder.add(corners)?;
        }
        self.at = scan.at;
        Ok(false)
    }
}
