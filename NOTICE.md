# Notices

Copyright (C) 2026 Jan-David Förster and the contributors to Hexactine Core. Contributors keep the copyright in their contributions; the
history of the repository names them. The works listed below belong to their own authors.

Hexactine Core is licensed under GPL-3.0-or-later ([LICENSE](LICENSE)). The interface between a page and the core, `interface/`, is licensed
under the MIT license ([interface/LICENSE](interface/LICENSE)), so that any page and any other core may use it.

- **FEniTop** ([missionlab/fenitop](https://github.com/missionlab/fenitop), GPL-3.0) by Yingqi Jia, Chao Wang and Xiaojia Shelly Zhang: the
  formulation of the optimization and the reference results. The fork used here is [Grumium/fenitop](https://github.com/Grumium/fenitop).
- **TopoloGUI** ([Grumium/topologui](https://github.com/Grumium/topologui), GPL-3.0): the Python version this core follows; `fixtures/examples/` and
  `reference/python-tests/` come from it.
- **FEniCSx** (LGPL-3.0) computed the reference results. It is not part of the core.
- The curved faces for STEP follow two published methods, written anew here: W. Jakob, M. Tarini, D. Panozzo, O. Sorkine-Hornung, *Instant field-aligned
  meshes*, 2015, and C. Loop, S. Schaefer, *Approximating Catmull-Clark subdivision surfaces with bicubic patches*, 2008.
- **Open CASCADE Technology** (LGPL-2.1 with the OCCT exception), compiled to WebAssembly by
  [occt-wasm](https://github.com/andymai/occt-wasm) 5.28.0 (MIT or Apache-2.0; its `SOURCE.txt` names the exact sources), reads and
  writes STEP files in the browser. The WebAssembly is delivered unchanged, as a file of its own; `module/config/occt-without-eval.ts` changes
  two functions of the JavaScript around it.
- **Manifold** ([elalish/manifold](https://github.com/elalish/manifold), package `manifold-3d` 4.0.0, Apache-2.0) cuts the surface of a result
  at the sides of the part. The command line links the same version through the crates `manifold3d` 0.5.1 and `manifold3d-sys` 4.0.1 of
  [manifold-csg](https://github.com/zmerlynn/manifold-csg) (Apache-2.0).
