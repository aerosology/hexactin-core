//! Fork-join thread pool. Threads claim small work items one after another, so fast and slow cores share the work
//! evenly, and an item's result never depends on the thread that computed it.
//!
//! `epoch` is odd while a region is open. A thread that wakes up late finds the region closed and goes back to waiting,
//! so nobody ever waits for a sleeper.

use std::any::Any;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

type Task<'a> = dyn Fn(usize) + Sync + 'a;

/// Polls before a waiting thread goes to sleep: long enough for the serial gaps between two loops of a solver.
const SPIN: u32 = if cfg!(miri) { 10 } else { 30_000 };

/// Keeps a frequently written word in its own cache line.
#[repr(align(128))]
struct Line<T>(T);

#[derive(Clone, Copy)]
struct Region {
    task: *const Task<'static>,
    items: usize,
    grain: usize,
}

pub struct Pool {
    epoch: Line<AtomicU32>,
    next: Line<AtomicUsize>,
    /// Threads that may currently look at `region`.
    active: Line<AtomicUsize>,
    region: UnsafeCell<Option<Region>>,
    /// A region is open or being opened: nested and concurrent calls run serially instead.
    busy: AtomicBool,
    threads: AtomicUsize,
    /// Threads that ever ran [`Pool::worker`].
    workers: AtomicUsize,
    /// Not 0 after a panic (or, in WebAssembly, a trap) on a pool thread.
    failed: AtomicU32,
    /// Items computed by the pool threads.
    helped: AtomicU64,
    stop: AtomicBool,
    sleepers: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
    /// For the threads beyond `threads`, which no region wakes.
    more: Condvar,
}

// SAFETY: `region` is the only field that is not `Sync` by itself. It is written only by the thread that owns `busy`, while
// `epoch` is even and `active` is 0. It is read only by a thread that counted itself in `active` and then still saw the
// region open. Both use SeqCst, so the writer waits for every such reader.
unsafe impl Sync for Pool {}
// SAFETY: the stored pointer is used only while `run`, which borrows its target, has not returned.
unsafe impl Send for Pool {}

impl Default for Pool {
    fn default() -> Self {
        Self::new()
    }
}

impl Pool {
    /// Everything runs on the caller.
    pub const fn new() -> Self {
        Self {
            epoch: Line(AtomicU32::new(0)),
            next: Line(AtomicUsize::new(0)),
            active: Line(AtomicUsize::new(0)),
            region: UnsafeCell::new(None),
            busy: AtomicBool::new(false),
            threads: AtomicUsize::new(1),
            workers: AtomicUsize::new(0),
            failed: AtomicU32::new(0),
            helped: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
            more: Condvar::new(),
        }
    }

    /// Including the caller. It may change between two regions; threads beyond it rest without using the processor.
    pub fn set_threads(&self, threads: usize) {
        let guard = self.sleep.lock().unwrap_or_else(PoisonError::into_inner);
        self.threads.store(threads.max(1), SeqCst);
        drop(guard);
        self.more.notify_all();
    }

    pub fn threads(&self) -> usize {
        self.threads.load(Relaxed)
    }

    pub fn helped(&self) -> u64 {
        self.helped.load(Relaxed)
    }

    /// The word the browser sets when a pool thread trapped, which Rust code cannot notice by itself.
    pub fn failed_ptr(&self) -> *const u32 {
        self.failed.as_ptr()
    }

    /// Calls `task(0)` to `task(items - 1)`, `grain` neighbors at a time, and returns when all are done.
    pub fn run(&self, items: usize, grain: usize, task: &Task<'_>) {
        let grain = grain.max(1);
        if self.threads() == 1 || items <= grain || self.busy.swap(true, Acquire) {
            (0..items).for_each(task);
            return;
        }
        let task: *const Task<'_> = task;
        // SAFETY: only the lifetime changes. `Open` ends the region and waits for its readers before `run` returns or unwinds.
        let task = unsafe { std::mem::transmute::<*const Task<'_>, *const Task<'static>>(task) };
        let region = Region { task, items, grain };
        // SAFETY: this thread owns `busy`, the region is closed and the previous one had no reader left.
        unsafe { *self.region.get() = Some(region) };
        self.next.0.store(0, Relaxed);
        self.epoch.0.fetch_add(1, SeqCst);
        let open = Open(self);
        if self.sleepers.load(SeqCst) > 0 {
            drop(self.sleep.lock().unwrap_or_else(PoisonError::into_inner));
            self.wake.notify_all();
        }
        self.claim(region);
        drop(open);
        assert!(self.failed.swap(0, SeqCst) == 0, "a pool thread failed");
    }

    fn claim(&self, region: Region) -> u64 {
        // SAFETY: the caller is `run` itself or is counted in `active`, so the borrow behind `task` is still alive.
        let task = unsafe { &*region.task };
        let mut count = 0;
        loop {
            let first = self.next.0.fetch_add(region.grain, Relaxed);
            if first >= region.items {
                return count;
            }
            let end = region.items.min(first + region.grain);
            (first..end).for_each(task);
            count += (end - first) as u64;
        }
    }

    /// Returns after the pool was stopped.
    pub fn worker(&self) {
        let number = 1 + self.workers.fetch_add(1, Relaxed);
        let mut done = 0;
        while let Some(epoch) = self.wait_for_region(number, done) {
            done = epoch;
            self.active.0.fetch_add(1, SeqCst);
            if self.epoch.0.load(SeqCst) == epoch {
                // SAFETY: counted in `active` and the region is still open, see `Sync`.
                let region = unsafe { *self.region.get() };
                let result: Result<u64, Box<dyn Any + Send>> =
                    catch_unwind(AssertUnwindSafe(|| region.map_or(0, |r| self.claim(r))));
                match result {
                    Ok(count) => {
                        self.helped.fetch_add(count, Relaxed);
                    }
                    Err(_) => self.failed.store(1, SeqCst),
                }
            }
            self.active.0.fetch_sub(1, SeqCst);
        }
    }

    /// The epoch of an open region this thread has not seen yet, or `None` to end. The caller of `run` has the number 0.
    fn wait_for_region(&self, number: usize, done: u32) -> Option<u32> {
        let open = || Some(self.epoch.0.load(SeqCst)).filter(|e| e & 1 == 1 && *e != done);
        let is_extra = || number >= self.threads.load(SeqCst);
        loop {
            for _ in 0..SPIN {
                if self.stop.load(Relaxed) {
                    return None;
                }
                let found = open(); // first: who sees a region then also sees how many threads it may have
                if is_extra() {
                    break;
                }
                if found.is_some() {
                    return found;
                }
                std::hint::spin_loop();
            }
            let mut guard = self.sleep.lock().unwrap_or_else(PoisonError::into_inner);
            while is_extra() && !self.stop.load(SeqCst) {
                guard = self.more.wait(guard).unwrap_or_else(PoisonError::into_inner);
            }
            self.sleepers.fetch_add(1, SeqCst);
            let found = loop {
                let found = open();
                if self.stop.load(SeqCst) || is_extra() {
                    break None;
                }
                if found.is_some() {
                    break found;
                }
                guard = self.wake.wait(guard).unwrap_or_else(PoisonError::into_inner);
            };
            self.sleepers.fetch_sub(1, SeqCst);
            if found.is_some() {
                return found;
            }
        }
    }
}

/// Closes the open region and waits for its readers, also when the caller's own item panicked.
struct Open<'a>(&'a Pool);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        let pool = self.0;
        pool.epoch.0.fetch_add(1, SeqCst);
        while pool.active.0.load(SeqCst) != 0 {
            // A trapped WebAssembly thread never leaves `active`. The instance is lost: trap here too, so that the page
            // notices and starts a new engine.
            #[cfg(target_arch = "wasm32")]
            if pool.failed.load(SeqCst) != 0 {
                core::arch::wasm32::unreachable();
            }
            std::hint::spin_loop();
        }
        pool.busy.store(false, Release);
    }
}

/// A pool with native threads, which end when it is dropped.
pub struct NativePool {
    pool: Arc<Pool>,
    handles: Vec<JoinHandle<()>>,
}

impl NativePool {
    pub fn new(threads: usize) -> std::io::Result<Self> {
        let mut native = Self {
            pool: Arc::new(Pool::new()),
            handles: Vec::new(),
        };
        for i in 1..threads {
            let pool = Arc::clone(&native.pool);
            let thread = std::thread::Builder::new().name(format!("topo-pool-{i}"));
            native.handles.push(thread.spawn(move || pool.worker())?);
        }
        native.pool.set_threads(threads);
        Ok(native)
    }
}

impl std::ops::Deref for NativePool {
    type Target = Pool;
    fn deref(&self) -> &Pool {
        &self.pool
    }
}

impl Drop for NativePool {
    fn drop(&mut self) {
        self.pool.stop.store(true, SeqCst);
        drop(self.pool.sleep.lock().unwrap_or_else(PoisonError::into_inner));
        self.pool.wake.notify_all();
        self.pool.more.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// A slice whose parts are written by different work items.
pub struct Parts<'a, T> {
    ptr: *mut T,
    len: usize,
    slice: PhantomData<&'a mut [T]>,
}

// SAFETY: access goes through `part`, whose caller guarantees that no two threads hold overlapping parts.
unsafe impl<T: Send> Sync for Parts<'_, T> {}

impl<'a, T> Parts<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            slice: PhantomData,
        }
    }

    /// For loops in which a check of every access would cost too much. What [`Parts::part`] demands holds for every
    /// access through it.
    pub fn as_ptr(&self) -> *mut T {
        self.ptr
    }

    /// `len` elements from `start`; panics outside the slice.
    ///
    /// # Safety
    /// While the returned part is alive, no other part may overlap it.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub unsafe fn part(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start <= self.len && len <= self.len - start);
        // SAFETY: inside the slice (checked above); exclusive by the caller's guarantee.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROUNDS: usize = if cfg!(miri) { 20 } else { 20_000 };

    fn squares(pool: &Pool, items: usize, grain: usize) -> Vec<usize> {
        let mut out = vec![0; items];
        let parts = Parts::new(&mut out);
        // SAFETY: every item has its own element.
        pool.run(items, grain, &|i| unsafe { parts.part(i, 1)[0] += i * i });
        out
    }

    #[test]
    fn every_item_runs_exactly_once() {
        for threads in [1, 2, 5] {
            let pool = NativePool::new(threads).unwrap();
            for round in 0..ROUNDS {
                let items = round % 67;
                assert_eq!(
                    squares(&pool, items, 1 + round % 4),
                    (0..items).map(|i| i * i).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn sleeping_threads_wake_up_and_help() {
        let pool = NativePool::new(3).unwrap();
        for _ in 0..3 {
            while pool.sleepers.load(SeqCst) < 2 {
                std::thread::yield_now();
            }
            let before = pool.helped();
            // Items wait until a second thread has taken one: this returns only if a sleeper woke up.
            let started = AtomicUsize::new(0);
            pool.run(2, 1, &|_| {
                started.fetch_add(1, SeqCst);
                while started.load(SeqCst) < 2 {
                    std::thread::yield_now();
                }
            });
            while pool.active.0.load(SeqCst) != 0 {
                std::hint::spin_loop();
            }
            assert!(pool.helped() > before);
        }
    }

    #[test]
    fn the_number_of_threads_may_change_between_regions() {
        let pool = NativePool::new(4).unwrap();
        for threads in [2, 4, 1, 3, 4] {
            pool.set_threads(threads);
            // A region returns only once as many threads as are allowed took part, and none that is not.
            for _ in 0..if cfg!(miri) { 2 } else { 200 } {
                let seen = Mutex::new(std::collections::HashSet::new());
                let count = || seen.lock().unwrap().len();
                pool.run(threads, 1, &|_| {
                    seen.lock().unwrap().insert(std::thread::current().id());
                    while count() < threads {
                        std::thread::yield_now();
                    }
                });
                assert_eq!(count(), threads);
                let seen = Mutex::new(std::collections::HashSet::new());
                pool.run(100, 1, &|_| {
                    seen.lock().unwrap().insert(std::thread::current().id());
                });
                assert!(seen.lock().unwrap().len() <= threads);
            }
        }
    }

    #[test]
    fn nested_calls_run_serially() {
        let pool = NativePool::new(3).unwrap();
        let count = AtomicUsize::new(0);
        pool.run(8, 1, &|_| {
            pool.run(5, 1, &|_| {
                count.fetch_add(1, Relaxed);
            })
        });
        assert_eq!(count.load(Relaxed), 40);
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_survives() {
        let pool = NativePool::new(3).unwrap();
        for bad in 0..10 {
            let result = catch_unwind(AssertUnwindSafe(|| pool.run(10, 1, &|i| assert!(i != bad, "expected"))));
            assert!(result.is_err());
            assert_eq!(squares(&pool, 4, 1), [0, 1, 4, 9]);
        }
    }

    #[test]
    #[should_panic]
    fn a_part_outside_the_slice_is_refused() {
        let mut data = [0; 4];
        let parts = Parts::new(&mut data);
        // SAFETY: the only part.
        let _ = unsafe { parts.part(3, 2) };
    }
}
