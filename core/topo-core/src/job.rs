//! A long computation in short steps, with a cancel word and typed errors.

use crate::pool::Pool;
use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Running,
    Done,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobError {
    Cancelled,
    OutOfMemory {
        bytes: usize,
    },
    BadInput(String),
    /// The iteration limit was reached first.
    NotConverged {
        iterations: usize,
    },
}

impl JobError {
    /// The stable name used across the browser boundary (`IssueCode` in `interface/protocol.ts`).
    pub fn code(&self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::OutOfMemory { .. } => "out-of-memory",
            Self::BadInput(_) => "bad-input",
            Self::NotConverged { .. } => "not-converged",
        }
    }
}

impl fmt::Display for JobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "cancelled"),
            Self::OutOfMemory { bytes } => write!(f, "not enough memory for {bytes} more bytes"),
            Self::BadInput(what) => write!(f, "{what}"),
            Self::NotConverged { iterations } => write!(f, "no convergence within {iterations} iterations"),
        }
    }
}

impl std::error::Error for JobError {}

/// The id of the job that shall stop. It is written into the shared memory while the core computes. As it
/// is an id and not a flag, a late cancel cannot hit the next job.
pub struct CancelWord(AtomicU32);

impl CancelWord {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// `id` is never 0.
    pub fn request(&self, id: u32) {
        self.0.store(id, Ordering::SeqCst);
    }

    pub fn as_ptr(&self) -> *const u32 {
        self.0.as_ptr()
    }
}

impl Default for CancelWord {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
pub struct Context<'a> {
    pub pool: &'a Pool,
    pub cancel: &'a CancelWord,
    pub id: u32,
}

impl Context<'_> {
    /// Call it at least once per solver iteration: it decides how fast a cancel takes effect.
    pub fn check_cancelled(&self) -> Result<(), JobError> {
        if self.cancel.0.load(Ordering::Relaxed) == self.id {
            Err(JobError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Between steps the caller reports progress and reads messages.
pub trait Job {
    fn step(&mut self, cx: &Context<'_>) -> Result<Status, JobError>;
}

/// An empty list with room for `len` elements, or an error instead of an abort when the memory does not suffice.
pub fn room_for<T>(len: usize) -> Result<Vec<T>, JobError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| JobError::OutOfMemory {
        bytes: len.saturating_mul(size_of::<T>()),
    })?;
    Ok(v)
}

pub fn try_collect<T>(items: impl ExactSizeIterator<Item = T>) -> Result<Vec<T>, JobError> {
    let mut list = room_for(items.len())?;
    list.extend(items);
    Ok(list)
}

pub fn try_vec<T: Clone>(value: T, len: usize) -> Result<Vec<T>, JobError> {
    let mut v = room_for(len)?;
    v.resize(len, value);
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancel_reaches_only_the_named_job() {
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let at = |id| {
            Context {
                pool: &pool,
                cancel: &cancel,
                id,
            }
            .check_cancelled()
        };
        assert_eq!(at(7), Ok(()));
        cancel.request(7);
        assert_eq!(at(7), Err(JobError::Cancelled));
        assert_eq!(at(8), Ok(()));
    }

    #[test]
    fn too_large_an_array_is_an_error() {
        let bytes = usize::MAX;
        assert_eq!(try_vec(0u8, bytes), Err(JobError::OutOfMemory { bytes }));
    }
}
