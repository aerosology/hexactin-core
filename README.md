# Hexactine Core

Hexactine Core is a program for topology optimization, written in Rust. For a part with given loads and supports it computes a design that carries
the loads with little material.

![From the part with loads and supports to the result](docs/images/from-part-to-result.png)

## Functions

- **Input:** STL and mesh files, in the browser also STEP
- **Loads and supports on faces:** fixed supports, forces, springs, loose bolts, solid and void zones, forces of uncertain
  direction, weight and other accelerations
- **Objectives:** stiffest part, highest natural frequency, compliant mechanism, or lightest part with any combination of limits on displacement,
  stress and natural frequency
- **Load cases:** several loads that act apart, for the mean or the worst of them or with limits that hold in each
- **Analysis of the finished part:** stress and deformation, in the browser also natural frequencies and buckling
- **Discretization:** grids of cubes with cells cut at the surface, body-fitted meshes, or the user's own mesh
- **Reproducibility:** the same result bit for bit on every computer and with any number of threads, with one [exception](docs/ARCHITECTURE.md)

In the browser the graphics card (WebGPU) can be used as an experimental option. Its results are equally accurate, but not identical bit for bit.

## Ways to use it

| Environment | Description |
|---|---|
| Command line | `hexactine optimize job.json result.stl`, see [Command line](docs/command-line.md) |
| Browser | WebAssembly module with threads and SIMD for any web page, see [Interface](interface/README.md). All computations run on the user's computer. |
| Rust | Crates `topo-core` (solver, optimization) and `topo-geom` (files, faces, conditions) |

## Getting started

Required are Node 22 or newer, [rustup](https://rustup.rs), and for the command line also [CMake](https://cmake.org), Git and a C++ compiler.

```bash
scripts/setup.sh              # installs the tools and packages and builds the WebAssembly
cd core && cargo run --release -p topo-cli -- optimize ../fixtures/jobs/bracket.json result.stl
```

| Command | Effect |
|---|---|
| `npm run build` | Builds the module for the browser in `module/dist/`; a page loads its file `worker.js` |
| `npm run build:wasm` | Builds the WebAssembly after a change in `core/` |
| `npm run check` | Runs all checks and tests. The browser tests need `scripts/setup.sh --browsers` once. |
| `npm run bench` | Opens a page that compares the solver on the graphics card with the one on the processor |

## Documentation

| Subject | Document |
|---|---|
| Methods and architecture | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Relation to FEniTop | [docs/architecture/fenitop.md](docs/architecture/fenitop.md) |
| Command line and job files | [docs/command-line.md](docs/command-line.md) |
| Use in a web page | [interface/README.md](interface/README.md) |
| Location of every source file | [docs/structure.md](docs/structure.md) |
| Test data and reference results | [fixtures/README.md](fixtures/README.md) |
| Planned functions | [ROADMAP.md](ROADMAP.md) |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Versions

From version 1.0 on, a job file or a web page that works with one version 1.x also works with every later one; a change that breaks this requires
version 2.0. What this covers in detail is described for [job files and the command line](docs/command-line.md#versions) and for the
[messages between page and core](interface/README.md#versions). The Rust crates are not covered: their functions can change in every version.

`package.json`, `core/Cargo.toml` and the tag `v<version>` have the same version number. The module states it in its first message, together with
the address of this source code.

## AI usage

Code, texts and documentation of Hexactine Core were largely developed with Claude (Anthropic), an AI model. Concept, decisions and responsibility
lie with the author. Automatic tests check the code.

## License

GPL-3.0-or-later; the folder `interface/` MIT. See [NOTICE.md](NOTICE.md). To contribute see [CONTRIBUTING.md](CONTRIBUTING.md).
