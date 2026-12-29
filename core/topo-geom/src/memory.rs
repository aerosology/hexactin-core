//! Growing arrays and tables that report missing memory instead of aborting.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use topo_core::job::JobError;
pub use topo_core::job::room_for;

pub fn push<T>(list: &mut Vec<T>, value: T) -> Result<(), JobError> {
    if list.len() == list.capacity() {
        let more = list.len().max(64);
        list.try_reserve(more).map_err(|_| out_of_memory::<T>(more))?;
    }
    list.push(value);
    Ok(())
}

pub fn append(list: &mut Vec<u8>, bytes: &[u8]) -> Result<(), JobError> {
    if list.capacity() - list.len() < bytes.len() {
        let more = list.len().max(bytes.len());
        list.try_reserve(more).map_err(|_| out_of_memory::<u8>(more))?;
    }
    list.extend_from_slice(bytes);
    Ok(())
}

/// Items a loop handles between two looks at the cancel word.
pub const CHUNK: usize = 1 << 14;

/// Room for exactly `more` values at the end of a list.
pub fn make_room<T>(list: &mut Vec<T>, more: usize) -> Result<(), JobError> {
    list.try_reserve_exact(more).map_err(|_| out_of_memory::<T>(more))
}

pub fn numbered(len: usize) -> Result<Vec<u32>, JobError> {
    let mut list = room_for(len)?;
    list.extend(0..len as u32);
    Ok(list)
}

fn out_of_memory<T>(len: usize) -> JobError {
    JobError::OutOfMemory {
        bytes: len.saturating_mul(size_of::<T>()),
    }
}

/// The hash is the same everywhere, and nothing depends on the order of the entries.
pub type Table<K> = HashMap<K, u32, BuildHasherDefault<Mix>>;

pub fn number_of<K: Hash + Eq>(table: &mut Table<K>, key: K, new: u32) -> Result<u32, JobError> {
    if table.len() == table.capacity() {
        let more = table.len().max(64);
        table.try_reserve(more).map_err(|_| out_of_memory::<(K, u32)>(more))?;
    }
    Ok(*table.entry(key).or_insert(new))
}

#[derive(Default)]
pub struct Mix(u64);

impl Hasher for Mix {
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|b| self.write_u64(u64::from(*b)));
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_u64(&mut self, value: u64) {
        let h = (self.0.rotate_left(23) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = h ^ (h >> 32);
    }

    fn finish(&self) -> u64 {
        self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
}
