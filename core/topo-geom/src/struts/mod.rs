mod bars;
mod beam;
mod dense;
mod design;
mod frame;
mod groups;
mod linear;
mod pads;
mod read;
mod region;
mod search;
mod size;
mod solid;
mod space;
mod thin;
mod triangles;
mod whole;

#[cfg(test)]
mod frame_tests;
pub use bars::{Bar, Strut, with_bars};
pub use design::{Design, Found, Learned, Wanted};
pub use frame::Layout;
pub use pads::{Part, check};
pub(crate) use pads::{faces, zones};
pub use read::{Quality, Struts, read};
pub(crate) use region::{Region, outside};
pub(crate) use triangles::Triangles;
pub use whole::{Whole, whole};
