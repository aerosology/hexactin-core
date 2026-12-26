# Working on Hexactine Core

In a fresh checkout run `scripts/setup.sh` first. How it is built: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

`npm run build:wasm` after every change in `core/`; `npm run build` for the module; `npm run check` runs all tests.

1. **Same result everywhere:** 1 and N threads, native and browser agree bit for bit.
2. **Correct first, then fast.** What shifts a result becomes a visible setting, never a silent default.
3. **Results depend neither on units nor on the mesh.** Every new quantity gets a test with scaled units and a refined mesh.
4. **Fixtures are not adjusted to make a test pass.**
5. A new test must be able to fail: break the code once on purpose, see it fail, undo the break.
6. Simple code: no layer, option or package without a present need. A comment says only what name, type and code do not.
7. A change that a page would not understand raises `INTERFACE`, see [interface/README.md](interface/README.md).
8. Nothing is computed on GitHub: no workflows. Run `npm run check` before a push.
9. American English. No attribution lines for AI tools in commits or pull requests. An agent never adds `Signed-off-by`: only a person can, see
   [CONTRIBUTING.md](CONTRIBUTING.md).
