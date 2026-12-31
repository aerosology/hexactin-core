# Hexactine Core

Topology optimization in Rust: takes a part with loads, springs and supports on its faces and finds a light shape that carries them. It runs

- **on the command line:** `hexactine optimize job.json result.stl`, see [docs/command-line.md](docs/command-line.md);
- **in the browser,** as WebAssembly with threads and SIMD, loaded as a module by any page that speaks its
  [interface](interface/README.md). No server computes, no data leaves the machine;
- **as Rust crates:** `topo-core` (solver) and `topo-geom` (files, faces, conditions).

It reads STL and mesh files, in the browser also STEP, computes on grids of cubes with exactly cut borders or on the cells of the mesh file, and has
supports, forces (also of uncertain direction), springs, loose bolts, solid and void zones, symmetry and mechanisms. The result is the same bit for bit
on every machine and any number of threads. A trial: a page may ask for the graphics card (WebGPU) to solve grids of cubes; the result is then as
exact, but not the same bit for bit.

## Start

Needs Node 22 or newer and [rustup](https://rustup.rs):

```bash
scripts/setup.sh              # toolchain, wasm-bindgen, npm packages, WebAssembly; add --browsers for the browser tests
cd core && cargo run --release -p topo-cli -- optimize ../fixtures/jobs/bracket.json result.stl
```

| Command | What it does |
|---|---|
| `npm run build` | the module for the browser in `module/dist/`: static files, `worker.js` is the one to load |
| `npm run build:wasm` | the WebAssembly after a change in `core/` |
| `npm run check` | all checks and tests: Rust, TypeScript, and browsers against the native core |
| `npm run bench` | a page that times the solver on the graphics card against the one on the processor |

For how it works see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), for what is in which file [docs/structure.md](docs/structure.md).

## Versions

`package.json`, `core/Cargo.toml` and the tag `v<version>` have the same number. The module says it in its first message, together with the address of this
source code.

## AI usage

Code, texts and documentation of Hexactine Core were largely developed with Claude (Anthropic), an AI model. Concept, decisions and responsibility
lie with the author. Automatic tests check the code.

## License

GPL-3.0-or-later; the folder `interface/` MIT. See [NOTICE.md](NOTICE.md). To contribute see [CONTRIBUTING.md](CONTRIBUTING.md).
