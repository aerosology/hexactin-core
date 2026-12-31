//! Reading text word by word and numbers from bytes. Every error names its line or its place.

use crate::memory::{push, room_for};
use topo_core::job::JobError;

pub fn bad<T>(what: impl Into<String>) -> Result<T, JobError> {
    Err(JobError::BadInput(what.into()))
}

/// Coordinates beyond this are refused, so that no volume can overflow.
const LARGEST: f64 = 1e60;

pub fn usable(x: f64) -> bool {
    x.abs() <= LARGEST
}

/// Ignores case.
pub fn starts_with(text: &[u8], word: &str) -> bool {
    text.get(..word.len())
        .is_some_and(|t| t.eq_ignore_ascii_case(word.as_bytes()))
}

pub fn find(bytes: &[u8], what: &[u8], from: usize) -> Option<usize> {
    let rest = bytes.get(from..)?;
    rest.windows(what.len()).position(|w| w == what).map(|at| from + at)
}

pub fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).trim().to_string()
}

pub fn quoted(word: &[u8]) -> String {
    let short: String = String::from_utf8_lossy(&word[..word.len().min(80)])
        .chars()
        .take(20)
        .collect();
    format!("\"{}\"", short.escape_debug())
}

pub fn number<T: std::str::FromStr>(word: &[u8]) -> Option<T> {
    std::str::from_utf8(word).ok()?.parse().ok()
}

pub fn at_line(bytes: &[u8], at: usize, error: JobError) -> JobError {
    let JobError::BadInput(what) = error else {
        return error;
    };
    let line = 1 + bytes[..at].iter().filter(|b| **b == b'\n').count();
    JobError::BadInput(format!("line {line}: {what}"))
}

pub struct Scanner<'a> {
    pub bytes: &'a [u8],
    pub at: usize,
}

impl<'a> Scanner<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub fn rest(&self) -> usize {
        self.bytes.len() - self.at
    }

    pub fn fail<T>(&self, what: impl std::fmt::Display) -> Result<T, JobError> {
        Err(at_line(self.bytes, self.at, JobError::BadInput(what.to_string())))
    }

    pub fn skip_space(&mut self) {
        while self.bytes.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    pub fn peek(&mut self) -> Option<&'a [u8]> {
        self.skip_space();
        let rest = &self.bytes[self.at..];
        let end = rest.iter().position(u8::is_ascii_whitespace).unwrap_or(rest.len());
        (end > 0).then(|| &rest[..end])
    }

    pub fn word(&mut self) -> Result<&'a [u8], JobError> {
        match self.peek() {
            Some(word) => {
                self.at += word.len();
                Ok(word)
            }
            None => self.fail("the file ends too early"),
        }
    }

    pub fn expect(&mut self, wanted: &str) -> Result<(), JobError> {
        match self.peek() {
            Some(word) if word.eq_ignore_ascii_case(wanted.as_bytes()) => {
                self.at += word.len();
                Ok(())
            }
            Some(word) => self.fail(format_args!("expected \"{wanted}\", found {}", quoted(word))),
            None => self.fail(format_args!("the file ends where \"{wanted}\" should follow")),
        }
    }

    pub fn number<T: std::str::FromStr>(&mut self) -> Result<T, JobError> {
        let word = match self.peek() {
            Some(word) => word,
            None => return self.fail("the file ends where a number should follow"),
        };
        match number(word) {
            Some(value) => {
                self.at += word.len();
                Ok(value)
            }
            None => self.fail(format_args!("{} is not a number that fits here", quoted(word))),
        }
    }

    pub fn coordinate(&mut self) -> Result<f64, JobError> {
        self.skip_space();
        let start = self.at;
        let value = self.number()?;
        if usable(value) {
            return Ok(value);
        }
        self.at = start;
        self.fail("a coordinate is not a usable number")
    }

    pub fn line(&mut self) -> &'a [u8] {
        let rest = &self.bytes[self.at..];
        let end = rest.iter().position(|b| *b == b'\n');
        self.at += end.map_or(rest.len(), |e| e + 1);
        rest[..end.unwrap_or(rest.len())].trim_ascii()
    }

    pub fn take(&mut self, len: usize) -> Result<&'a [u8], JobError> {
        match self.at.checked_add(len).and_then(|end| self.bytes.get(self.at..end)) {
            Some(part) => {
                self.at += len;
                Ok(part)
            }
            None => bad(format!(
                "the file is cut off: {len} more bytes should follow after byte {}, there are {}",
                self.at,
                self.rest()
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl Type {
    pub fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub fn whole(self) -> bool {
        !matches!(self, Self::F32 | Self::F64)
    }

    /// `bytes` are as many as [`Type::size`] says. Whole numbers above 2⁵³ are of no use as numbers of points or cells,
    /// so f64 holds all that matter.
    pub fn read(self, bytes: &[u8], big: bool) -> f64 {
        let mut b = [0; 8];
        for (i, x) in bytes.iter().enumerate().take(8) {
            b[if big { bytes.len() - 1 - i } else { i }] = *x;
        }
        let four = [b[0], b[1], b[2], b[3]];
        match self {
            Self::I8 => f64::from(b[0] as i8),
            Self::U8 => f64::from(b[0]),
            Self::I16 => f64::from(i16::from_le_bytes([b[0], b[1]])),
            Self::U16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
            Self::I32 => f64::from(i32::from_le_bytes(four)),
            Self::U32 => f64::from(u32::from_le_bytes(four)),
            Self::F32 => f64::from(f32::from_le_bytes(four)),
            Self::I64 => i64::from_le_bytes(b) as f64,
            Self::U64 => u64::from_le_bytes(b) as f64,
            Self::F64 => f64::from_le_bytes(b),
        }
    }

    pub fn read_all(self, bytes: &[u8], big: bool) -> Result<Vec<f64>, JobError> {
        let mut out = room_for(bytes.len() / self.size())?;
        for one in bytes.chunks_exact(self.size()) {
            push(&mut out, self.read(one, big))?;
        }
        Ok(out)
    }
}

/// Larger counts fit into no browser, where sums of them would overflow.
pub fn index(value: f64) -> Option<usize> {
    ((0.0..2147483648.0).contains(&value) && value.fract() == 0.0).then_some(value as usize)
}

pub fn points(numbers: &[f64]) -> Result<Vec<[f64; 3]>, JobError> {
    let mut out = room_for(numbers.len() / 3)?;
    for (i, p) in numbers.as_chunks::<3>().0.iter().enumerate() {
        if !p.iter().all(|x| usable(*x)) {
            return bad(format!(
                "point {i} (counted from 0) has a coordinate that is not a usable number"
            ));
        }
        push(&mut out, *p)?;
    }
    Ok(out)
}
