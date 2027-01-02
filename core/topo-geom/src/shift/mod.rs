//! Moves the surface that an optimization has made evenly inwards or outwards: the last step from a smoothed result to one that just keeps
//! its limits. The sides of the part stay, and so do its holes and the faces under supports and loads, which are sides as well.

mod field;
mod search;
mod thickness;

pub(crate) use field::sheet;
pub use field::{Shape, Shifting};
pub use search::{Adjustment, Learned, Limit, Limits, Tried, check};

#[cfg(test)]
mod tests;
