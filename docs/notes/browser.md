# Working notes: threads and memory

These notes supplement [Execution in the browser](../architecture/how-it-runs.md). They contain rules for changes to the code and measurements
that explain them.

## Rules for new code

- **Reproducibility.** The system check returns a checksum of its solution, and a test compares it for different numbers of threads. Every new
  parallel loop needs a test of the same kind. The linter refuses functions of the Rust standard library that round differently on different
  platforms (`core/clippy.toml`); `topo_core::math` contains replacements.
- **Cancellation.** A job implements `Job::step`. Longer loops call `Context::check_cancelled` at least once per solver iteration.
- **Errors.** Large arrays are allocated with `try_vec`, which returns an error instead of ending the program. The code of an error in
  `JobError::code()` (Rust) must be one of `IssueCode` (TypeScript) and be listed in `CORE_CODES` in `module/src/engine.ts`. Otherwise it is
  treated as a crash, and the core is discarded.
- **Density during a run.** The relay copies the density from the memory of the core. Until it has done so, the core must not write the next one.
- **Memory in inner loops.** No memory is allocated in inner loops, because in WebAssembly all threads share a single lock for this. With a
  separate buffer for each row of nodes, the density filter was no faster with 4 threads than with 1. `Layout::node_rows_with` therefore provides
  one buffer for each block of rows.

## Jobs of many parts

A natural frequency as the goal, and the natural frequencies and buckling of a finished part are single jobs for the page but consist of many jobs of the
engine. `conductor.ts` stands between the page and the relay and tells both kinds apart by their numbers: the page counts from 1, the parts from
2³¹ on. Three rules follow:

- **Cancellation.** A `cancel` for such a job must not reach the relay, because the variable in shared memory holds one number only, and that of the
  current part has to be there.
- **Kept runs.** Such an optimization keeps its state in `conducted.ts`, not in the engine. Every job that replaces the optimization in the engine
  has to make it forget that state (`REPLACING`), otherwise `resume` would go on with the wrong one.
- **Arrays.** Results of a run that can go on are copied for the page, since the run still needs them. All others are transferred.

The code is loaded with the first such job, so the other jobs do not pay for it.

## Thread pool

The core has a thread pool of its own (`pool.rs`). The threads take small blocks of work one after another, so fast and slow processor cores are
used equally well. Waiting threads poll for new work for a short time and then sleep. A parallel loop within another one runs on a single thread.

## Search for the number of threads

By default a run starts with two thirds of the logical processors. This number can be far too large: on a computer with 32 logical processors, 21
threads took 1.4 times as long as 10. `module/src/thread-choice.ts` therefore searches for a better one:

1. **Halving.** After the first iteration the number is halved repeatedly as long as this is not slower. Each number is measured for at least 0.05
   s.
2. **Comparison with the neighbors.** The current number and the next higher or lower one alternate for four measurements of at least 0.2 s each.
   A lower number is adopted if it is not slower, a higher one only if it saves at least 3 % of the time.
3. **Repetition.** The comparison is repeated later in the run, because the best number can change when the processor becomes warmer.

Time spent waiting for the graphics card is not counted. The search requires no additional iterations, because the number of threads does not
affect the result. A page can also prescribe a fixed number.

The command line (`core/topo-cli/src/threads.rs`) only halves. It starts with all logical processors and measures each number for at least 0.2 s and two
iterations. On a computer with 32 logical processors a bracket took 8.3 s with 8 threads, and 12 to 16 s with 32.

## Growth of the memory

The memory of a WebAssembly program grows on demand. The standard allocator requests as little as 64 KB at a time. In Chromium on Windows each
request takes longer the more memory is in use: 0.5 ms at 400 MB and 5 ms at 1.2 GB. One half of a 2D beam with 480,000 cells caused 10,000
requests, and its first iteration took 72 s.

`core/topo-wasm/src/memory.rs` therefore requests an additional eighth of the current size each time, but at most 64 MB. The same problem then
needs 50 requests. The disadvantage is that near the limit of 4 GB a single large array may find up to 64 MB less space.

## Toolchain

All builds use the same nightly version of Rust (`core/rust-toolchain.toml`), because the build with threads needs `build-std` and the
computational kernels need `portable_simd`.
