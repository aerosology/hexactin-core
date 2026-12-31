# The interface between a page and a compute core

A page can compute with any core that is a worker script and speaks the messages of [protocol.ts](protocol.ts). Nothing else passes
between them: no shared memory, no functions. Neither side has to know how the other is built. This folder has the MIT license.

| File | What it is |
|---|---|
| [protocol.ts](protocol.ts) | Every message, every kind of job, and `INTERFACE`, the number of this version. Both sides follow it. |
| [client.ts](client.ts) | The page's side, ready to use. A page may write its own instead. |

## Loading a core

A core is a folder of static files with a module script `worker.js` in it, served from the address of the page:

```ts
const engine = new EngineClient(() => new Worker('/core/0.20.0/worker.js', { type: 'module' }));
const { result } = await engine.run({ kind: 'system-check', cells: 64 });
```

Threads need a cross-origin isolated page (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, the
second one on the files of the core as well). Without that the core computes on one thread. A Content-Security-Policy needs
`script-src 'self' 'wasm-unsafe-eval'`, `worker-src 'self'` and `connect-src 'self'`.

With `graphics` in `init` a core may solve on the graphics card where the browser offers one (WebGPU); `ready` then names the card or says why none
computes. The result is as exact, but not the same bit for bit, so a page asks for it only when its user has chosen that. `setGraphics` of
`client.ts` starts the core anew with the other choice.

With `threads` in `init` a core computes on exactly so many. Without it an optimization may change the number while it runs; each `Iteration` says how many
computed it, and the result is the same. `setThreads` of `client.ts` starts the core anew with another number.

## The order of the messages

```
page                                     core
 init {build?, threads?, graphics?} ──▶
                                ◀──      ready {interface, capabilities}      or fatal {message}
 start {id, spec}               ──▶
                                ◀──      progress {id, progress}              any number of times
 density-read {id}              ──▶                                           after each progress with a density
                                ◀──      done {id, result, ms}                or failed {id, issue}, exactly one
```

- **One job at a time.** Another `start` meanwhile fails with `busy`. The page counts `id` up from 1.
- **`cancel {id}`** ends a job with `failed` and the code `cancelled`. A page may replace a core that takes longer than it wants to wait:
  it ends the worker and starts a new one.
- **`stop {id}`** ends an optimization after the running iteration with a `done` and the design reached so far. `resume` goes on from it.
- **`fatal`** ends the core. Nothing of it can be used any more; the page starts a new worker. It may come at any time.
- **What a core keeps** between jobs is the part opened last, for `group-faces`, `plan-grid` and `fit-mesh`, and the last optimization, for `resume`.
  Everything else is in the job itself, so files and optimizations may run on two workers.
- **An optimizer of one's own** needs no part of the core: `analyze-part` places a part once, `evaluate` then takes a design and gives back the
  compliance and the volume with their derivatives, for one or several loads, and `deform` says how the solid part moves under each. The core
  decides nothing about the next design. `place-density` takes a finished part instead of a design, and `displace` says how that moves
  under any forces at its nodes, also under those of its conditions, which `place-density` returns with the solid share of each cell.
  With a `tolerance` it stops early and also returns the forces `left`, which are missing for an exact displacement: several times faster for a
  method that improves on it.
  A part that is the same on both sides of a plane, loads and supports too, may be placed by `half`: once for forces whose image acts beyond the plane
  and once for those that are reversed there. Each half takes about half of the time and memory, and two cores can compute them side by side.
  The core keeps the last `analyze-part` or the last optimization, not both.
- **Kinds of jobs** are the keys of `Jobs` in `protocol.ts`, with what each takes, reports and returns. A core that lacks one answers `bad-input`.

## Large arrays

Every array is moved (a transfer list with `postMessage`), not copied: this costs the same few microseconds for any size. The sender cannot
use it afterwards. A page that still needs an array of a job leaves it out of the transfer list; `client.ts` moves only the bytes of a file, the
design of an `evaluate` and the forces of a `displace`.

A running optimization reports about 20 times a second at most. The density comes with a report only if the page has answered the one
before with `density-read`, otherwise the report has `null` in its place. So a slow page gets the newest state and never a queue.

From the core's memory to the page, measured in Chromium on 4 processors:

| Values | on the way | of that, the page is busy | copied instead of moved |
|--:|--:|--:|--:|
| 343,000 | 0.6 ms | 0.01 ms | 1.4 ms |
| 1,000,000 | 1.2 ms | 0.01 ms | 3.9 ms |
| 5,100,000 (the largest grid) | 6.5 ms | 0.02 ms | 21 ms |

## Versions

`INTERFACE` rises with every change that the other side would not understand: a message or field that is renamed, removed, newly
required or means something else. What is only added and may be ignored leaves it as it is, and so does a new kind of job or condition: a page that
uses one needs a core of the version that brought it. A core says its number in `ready`; the client refuses another
one with a message. The version of the core itself is independent of it.
