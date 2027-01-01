//! All struts of a part from those of its computed share, and back.

use super::frame::Layout;
use crate::vector::{Vec3, add, length, scale, sub};

/// The struts of the whole part. `from` tells which bar of the share each comes from, so that a page can treat images alike.
pub struct Whole {
    pub layout: Layout,
    pub joint_of: Vec<usize>,
    pub from: Vec<usize>,
}

pub fn whole(share: &Layout, planes: [bool; 3]) -> Whole {
    let mut all = Whole {
        layout: Layout::default(),
        joint_of: vec![],
        from: vec![],
    };
    for image in (0..8).filter(|image| (0..3).all(|d| planes[d] || image >> d & 1 == 0)) {
        let turns = |d: usize| image >> d & 1 == 1;
        // Joints in a plane are their own images, and those of the image before it.
        let mut new = vec![];
        for (j, p) in share.joints.iter().enumerate() {
            let at = [0, 1, 2].map(|d| if turns(d) { -p[d] } else { p[d] });
            let known = (0..all.joint_of.len()).find(|n| all.joint_of[*n] == j && all.layout.joints[*n] == at);
            new.push(known.unwrap_or_else(|| {
                all.layout.joints.push(at);
                all.layout.pads.push(share.pads[j]);
                all.joint_of.push(j);
                all.joint_of.len() - 1
            }));
        }
        for (b, ends) in share.bars.iter().enumerate() {
            let ends = ends.map(|j| new[j]);
            if !all.layout.bars.contains(&ends) {
                all.layout.add_bar(ends, share.diameters[b], share.added[b]);
                all.from.push(b);
            }
        }
    }
    all
}

/// Where the line between two places on both sides of a plane passes through it
pub(super) fn on_plane_between(p: Vec3, q: Vec3, d: usize) -> Vec3 {
    let mut middle = add(p, scale(sub(q, p), p[d] / (p[d] - q[d])));
    middle[d] = 0.0;
    middle
}

/// Every bar turned to the computed side of each plane, in two parts if it passes through it. Joints within `near` are one.
pub(super) fn turned_here(whole: &Layout, planes: [bool; 3], near: f64) -> Layout {
    let mut whole = whole.clone();
    for d in (0..3).filter(|d| planes[*d]) {
        for b in 0..whole.bars.len() {
            let [p, q] = whole.bars[b].map(|j| whole.joints[j]);
            if p[d] * q[d] < 0.0 && p[d].abs().min(q[d].abs()) > near {
                whole.divide(b, on_plane_between(p, q, d));
            }
        }
    }
    let mut all = Layout::default();
    for (b, [x, y]) in whole.bars.iter().enumerate() {
        let (p, q) = (whole.joints[*x], whole.joints[*y]);
        let turns = [0, 1, 2].map(|d| planes[d] && p[d] + q[d] < 0.0);
        let mut joint = |j: usize, p: Vec3| {
            let at = [0, 1, 2].map(|d| if turns[d] { -p[d] } else { p[d] });
            let known = (0..all.joints.len())
                .find(|n| length(sub(all.joints[*n], at)) <= near && all.pads[*n] == whole.pads[j]);
            known.unwrap_or_else(|| {
                all.joints.push(at);
                all.pads.push(whole.pads[j]);
                all.joints.len() - 1
            })
        };
        let ends = [joint(*x, p), joint(*y, q)];
        all.add_bar(ends, whole.diameters[b], whole.added[b]);
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two struts that cross in the plane, each the image of the other
    #[test]
    fn a_strut_through_a_plane_keeps_both_its_parts() {
        let mut drawn = Layout {
            joints: vec![[3.0, 0.0, 0.0], [-1.0, 4.0, 0.0], [-3.0, 0.0, 0.0], [1.0, 4.0, 0.0]],
            pads: vec![None; 4],
            ..Layout::default()
        };
        drawn.add_bar([0, 1], 1.0, true);
        drawn.add_bar([2, 3], 1.0, true);
        let share = turned_here(&drawn, [true, false, false], 1e-9);
        let meeting = [0.0, 3.0, 0.0];
        for end in [[3.0, 0.0, 0.0], [1.0, 4.0, 0.0]] {
            let is_it = |[a, b]: &[usize; 2]| {
                let ends = [share.joints[*a], share.joints[*b]];
                ends == [end, meeting] || ends == [meeting, end]
            };
            assert!(share.bars.iter().any(is_it), "{share:?}");
        }
        assert!(share.joints.iter().all(|p| p[0] >= 0.0));
    }
}
