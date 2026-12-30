# Notes: Browser, memory, threads

> **Working notes for whoever changes the code:** dense, with measurements and exceptions. For how it works in plain words read [how-it-runs.md](../architecture/how-it-runs.md).

```
 any page                  module/src: worker.js        module/src: core-worker         pool workers
 interface/client.ts  ◀──▶ relay.ts                ◀──▶ engine.ts               ◀──▶    the same WebAssembly module,
                   messages  always answers    cancel   one job at a time, in steps     the same shared memory
                             only              word
```

| Path | What it is |
|---|---|
| `core/topo-core` | The computations. Pure Rust, no browser, no I/O. `pool.rs` threads, `job.rs` steps, cancel and errors, `check.rs` the system check; `problem.rs`, `discretization.rs` and `opt.rs` the contracts of the solver. |
| `core/topo-geom` | Reads STL and mesh files, checks their surface, groups it into faces, puts conditions onto a grid or mesh, and runs a part (`run.rs`). It may use `topo-core`, never the other way round. |
| `core/topo-wasm` | Thin `wasm-bindgen` exports, one struct per kind of job; `arrays.rs` hands arrays to JavaScript. |
| `core/topo-cli` | The command line, see [command-line.md](../command-line.md). |
| `core/build.mjs` | Builds the two WebAssembly variants into `module/src/wasm/`: `threaded` (shared memory) and `single` (pages without cross-origin isolation). |
| `interface` | What a page and a core say to each other, see [its description](../../interface/README.md). |
| `module` | The core for the browser. `worker.ts` is what a page loads, `relay.ts` its side of the interface; `host.ts`/`engine.ts` run in the worker of the core, `jobs.ts` has one case per kind of job. `config/delivery.ts` adds license texts and compressed files to `module/dist/`. |
| `fixtures` | Reference values and test geometry, see [fixtures/README.md](../../fixtures/README.md). |
| `reference` | The Python scripts that computed them. |

## Rules that hold everywhere

1. **The same result on every machine.** Work is split into fixed items, and every sum has a fixed order. Only then are 1 and N
   threads, native and browser equal bit for bit. No relaxed SIMD, no fused multiply-add behind a feature flag, no sum over "whatever a
   thread computed". The one exception is the [graphics card](solver.md#the-graphics-card-a-trial). The system check proves it for the foundation; every new kernel gets the same test. Functions of
   Rust's standard library that round differently natively and in the browser are refused by a lint (`core/clippy.toml`; use `topo_core::math`).
2. **Short steps.** A job implements `Job::step`. Inside long loops it calls `Context::check_cancelled` at least once per solver
   iteration. The relay writes the job's id into the cancel word in shared memory, so a cancel works while the core computes.
   If nothing happens within 0.9 seconds, the client replaces the whole worker.
3. **A crash is survivable.** A trap, a panic or any exception without a code of its own ends the WebAssembly instance; the
   client starts a new one and the job fails with `crashed`. Nothing of the old memory is used again.
4. **Errors are typed.** `JobError` in Rust and `IssueCode` in TypeScript carry the same names. Allocation of large arrays goes through
   `try_vec`, which returns an error instead of aborting.
5. **The page owns what it gets.** No memory is shared with it. The density of a running optimization is read from the core's memory by the relay, which copies
   it once and moves the copy to the page; until then the core does not write the next one. So nobody reads memory that was
   reused or freed.

## Threads

The pool is our own (`pool.rs`), not Rayon: the first solvers were measured with it. Threads claim small items one after another, so
fast and slow cores share the work. Waiting threads spin briefly, then sleep. A call inside a parallel region runs serially.
By default two thirds of the logical processors compute; beyond that the solver waits for memory: on 12 logical
processors 8 threads were as fast as 12.

An optimization starts with these and then looks for the best number itself (`module/src/thread-choice.ts`), unless the page asks for a
fixed one. After the first iteration it halves the number for as long as that is not slower, with a sample of 0.05 seconds each: with 32 logical
processors 21 threads took 1.4 times as long as 10. Then the present number and the next one up or down take turns for four samples of at least
0.2 seconds each, the faster one stays, and after a while it looks again, as a warm computer may want another number than a cool one. This costs no
extra work, because the result does not depend on the number of threads. Threads that are not in use sleep in the pool. The time that the core
waits for the graphics card is left out.

**No memory is taken in inner loops.** In WebAssembly all threads share one lock for it, so a buffer per row of nodes made the threads wait for each other:
the density filter was no faster with 4 threads than with 1. `Layout::node_rows_with` gives each block of rows one buffer.

**The memory grows in large steps** (`core/topo-wasm/src/memory.rs`), beyond what is asked for by an eighth and at most 64 MB. The allocator of the standard library takes
64 KB more whenever something small finds no room, and on Windows Chromium takes the longer for that the more memory there is: 0.5 ms at 400 MB, 5 ms at 1.2 GB.
Beam 2D with 480,000 cells by half did it 10,000 times up to 1.9 GB, and its first iteration took 72 s. Now it is 50 times.
Near 4 GB a single large array may find up to 64 MB less room for it.

One nightly toolchain is pinned for all builds (`core/rust-toolchain.toml`), because the threaded build needs `build-std` and the kernels
need `portable_simd`.
