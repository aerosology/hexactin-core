# Roadmap

This page shows what is planned for Hexactine Core and in which order. It contains no dates and is not a promise: the order can change, and an item
can be dropped if it does not prove itself. What the program can do today is listed in the [README](README.md#functions).

Each item links to an issue with the details. Comments and ideas are welcome there; see also [Contributing](CONTRIBUTING.md).

## Now: version 1.0

- **Lightest part that is strong enough** ([#50](https://github.com/aerosology/hexactine-core/issues/50)): an objective that minimizes the volume
  while the stress stays below a permitted value.
- **Stable formats** ([#51](https://github.com/aerosology/hexactine-core/issues/51)): job files and the messages between page and core that work with
  1.0 also work with every later 1.x version.

## Later

Not part of version 1.0.

### Command line

- **Finished programs to download** ([#65](https://github.com/aerosology/hexactine-core/issues/65)): the command line for Windows, macOS and
  Linux, so that nobody has to build it from the source code.

### 3D printing

Today the core assumes solid material with the same properties in all directions. Parts from filament printers (FDM) differ from this in
two ways: they are weaker between the layers, and inside they are usually filled only in part.

- **Evaluation of printed parts** ([#53](https://github.com/aerosology/hexactine-core/issues/53)): strength between the layers, then walls and infill,
  then the actual paths from sliced G-code.
- **Optimization for printed parts** ([#54](https://github.com/aerosology/hexactine-core/issues/54)): designs that take the layers into account, and
  later walls and infill.
- **Printability** ([#55](https://github.com/aerosology/hexactine-core/issues/55)): showing overhangs that need support, and possibly avoiding them
  during the optimization.
