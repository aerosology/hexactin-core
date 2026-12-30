//! Lets the memory grow in large steps. The allocator of the standard library takes no more than it needs, down to 64 KB at a
//! time, and on Windows each step takes the longer the more memory there is already: 5 ms at 1.2 GB, thousands of times in a fine grid.

use std::alloc::{GlobalAlloc, Layout, System};
use std::arch::wasm32::memory_size;
use std::sync::atomic::{AtomicBool, Ordering::*};

const PAGE: usize = 1 << 16;
/// The pages that wasm32 can address: 4 GB.
const PAGES: usize = 1 << 16;
/// A step is this part of the memory there is or, if that is less, of what can still come, but not more than `MOST`: a large array finds no
/// room in a step that is smaller than it, so near 4 GB it lacks what the step took.
const SHARE: usize = 8;
const MOST: usize = 1 << 26;

struct InSteps {
    /// A thread is making the memory grow: one step is enough for all.
    busy: AtomicBool,
}

#[global_allocator]
static MEMORY: InSteps = InSteps {
    busy: AtomicBool::new(false),
};

impl InSteps {
    /// Where `take` made the memory grow, it grows by a step more, which stays with the allocator for what comes next.
    fn and_more(&self, take: impl FnOnce() -> *mut u8) -> *mut u8 {
        let before = memory_size(0);
        let taken = take();
        let now = memory_size(0);
        if now > before && !self.busy.swap(true, Acquire) {
            let size = (now.min(PAGES - now) / SHARE * PAGE).min(MOST);
            if size > 0
                && let Ok(step) = Layout::from_size_align(size, 16)
            {
                // SAFETY: the size is not 0, and what was taken goes back as it is. Without room for it nothing happens.
                unsafe {
                    let more = System.alloc(step);
                    if !more.is_null() {
                        System.dealloc(more, step);
                    }
                }
            }
            self.busy.store(false, Release);
        }
        taken
    }
}

// None of it may be inlined. The allocator keeps the size of a piece right before it, and the compiler takes a fresh piece for
// memory of its own with nothing before it: a `dealloc` inlined next to the `alloc` read no size there and always stopped the core.
// SAFETY: `System` does all of it, with the arguments as they came.
unsafe impl GlobalAlloc for InSteps {
    #[inline(never)]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: see above.
        self.and_more(|| unsafe { System.alloc(layout) })
    }
    #[inline(never)]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: see above.
        self.and_more(|| unsafe { System.alloc_zeroed(layout) })
    }
    #[inline(never)]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: see above.
        unsafe { System.dealloc(at, layout) }
    }
    #[inline(never)]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: see above.
        self.and_more(|| unsafe { System.realloc(at, layout, size) })
    }
}
