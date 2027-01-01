# Working on Hexactine Core

In a fresh checkout run `scripts/setup.sh` first. To find a file, a function or where a change starts:
[docs/structure.md](docs/structure.md); a new or renamed file gets its line there. Methods, measurements and limits:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and its pages. [docs/notes/](docs/notes) contains only what a change to the code needs beyond that.
Both are written in complete sentences for readers, with the same terms.

`npm run build:wasm` after every change in `core/`; `npm run build` for the module; `npm run check` runs all tests.

1. **Same result everywhere:** 1 and N threads, native and browser agree bit for bit.
2. **Correct first, then fast.** What shifts a result becomes a visible setting, never a silent default.
3. **Results depend neither on units nor on the mesh.** Every new quantity gets a test with scaled units and a refined mesh.
4. **Fixtures are not adjusted to make a test pass.**
5. A new test must be able to fail: break the code once on purpose, see it fail, undo the break.
6. Simple code: no layer, option or package without a present need. A comment says only what name, type and code do not.
7. A job file or a page that works with one version 1.x works with every later one: nothing in `interface/protocol.ts` or a job file is renamed,
   removed, newly required or changed in meaning, and the faces of a job file keep their numbers. See [interface/README.md](interface/README.md#versions) and
   [docs/command-line.md](docs/command-line.md#versions).
8. Nothing is computed on GitHub: no workflows. Run `npm run check` before a push.
9. American English. No attribution lines for AI tools in commits or pull requests. An agent never adds `Signed-off-by`: only a person can, see
   [CONTRIBUTING.md](CONTRIBUTING.md).
10. **Finish a refactoring:** move every caller, delete the old way, leave no wrapper around it. Results stay the same bit for bit, tests change
    only where a call does. A change of behavior is a commit of its own.
11. **Green tests are not enough.** Go through the paths a change touches that no test covers: cubes and free meshes, processor and graphics card,
    a single layer of cells, symmetry, contact, a resumed run, a cancel. Someone other than the author reviews it.
    A review of the whole repository also reports code nobody uses, with the search that found no user, and removes it only once it is agreed;
    the command line, the module and `interface/` count as users.
12. **What is too large does not grow:** a file over about 800 lines gets nothing new; that goes into a module of its own. A function may be long as
    long as it does one thing. Shorter is not better by itself.
