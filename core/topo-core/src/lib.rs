//! The computations. Pure Rust: the browser layer is `topo-wasm`, the native command line `topo-cli`.
//!
//! Every parallel loop runs on [`pool::Pool`], and every sum has a fixed order, so a result depends neither on the
//! number of threads nor on whether it was computed natively or in a browser.

#![cfg_attr(not(test), warn(clippy::disallowed_methods))]
#![feature(portable_simd)]

pub mod accelerator;
mod at_part;
mod banded;
mod bodies;
pub mod check;
pub mod discretization;
pub mod eigen;
pub mod faces;
pub mod finished;
mod fronts;
mod gradients;
pub mod grid;
pub mod job;
pub mod masses;
pub mod math;
pub mod mesh;
pub mod opt;
pub mod pool;
pub mod problem;
mod stress;
pub mod symmetry;
pub mod vector;
