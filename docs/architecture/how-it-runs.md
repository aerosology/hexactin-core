# Execution in the browser

[Overview](../ARCHITECTURE.md)

In the browser the core runs as WebAssembly, a portable binary format that is compiled to machine code. The computation takes place in separate
threads (*web workers*), so the page remains responsive at all times.

## Components

```mermaid
flowchart LR
    page["Page"] <-->|messages| conductor["Conductor<br>jobs of many parts"]
    conductor <--> relay["Relay<br>protocol, cancellation"]
    relay <--> engine["Engine<br>one job at a time"]
    engine <--> pool["Thread pool<br>shared memory"]
```

| Component | Task |
|---|---|
| Conductor | Runs the jobs that ask the engine many times: the worst of several [load cases](load-cases.md), a limited stress in each, a [natural frequency as the goal](frequency-goal.md), [natural frequencies and buckling](eigenvalues.md). Passes on all others. Nearly all of their own computations take place in further workers. |
| Relay | Communicates with the page by the [message protocol](../../interface/README.md). Performs no computation and can therefore always respond. |
| Engine | Executes one job at a time, divided into short steps, and reports progress between them. |
| Thread pool | Executes parallel loops. All threads operate on the same memory. |

Engine and thread pool share their memory with the relay but never with the page. Results are passed to the page as copies.

## Cancellation and failure

**Cancellation.** The relay writes the number of the job into a variable in shared memory. The engine reads this variable at least once per solver
iteration and then ends the job. If it does not respond within 0.9 seconds, the page terminates the worker and starts a new one. Without shared
memory, see [below](#number-of-threads), a cancellation takes effect only between two steps of a job.

**Failure.** After a crash the WebAssembly instance is discarded together with its memory, the job is reported as failed, and a new instance is
started. Failed allocations of large arrays are handled as ordinary errors.

## Number of threads

By default the core uses two thirds of the logical processors, because memory bandwidth rather than computing power limits the solver. During an
optimization it measures the time with other numbers of threads and adopts the fastest. This does not affect the result.

Browsers permit shared memory only for pages that are *cross-origin isolated*, which requires certain HTTP headers, see the [interface
description](../../interface/README.md). Without isolation a variant with a single thread is used.

## Reproducibility

Floating-point addition is not associative: the order of the summands affects the last digits. In an iterative optimization such differences can
grow. The core therefore fixes everything that influences rounding:

- Loops are divided into blocks whose size does not depend on the number of threads, and partial sums are always added in the same order.
- Instructions whose result depends on the processor, such as relaxed SIMD or optional fused multiply-add, are not used.
- Elementary functions such as $`\tanh`$ are implemented in the core itself, since those of the platforms round differently.

Native and WebAssembly builds consequently yield bit-identical results. The [graphics card](solver.md#graphics-card) is the only exception.

---

Rules for new code, threads and memory: [working notes](../notes/browser.md)
