use super::*;
use topo_core::symmetry::Turn;

const GRID: Grid = Grid {
    cells: [12, 5, 4],
    size: [1.0; 3],
    origin: [0.0; 3],
};

#[test]
fn what_lies_around_a_part_moves_with_its_nearest_side_however_far_away() {
    let count = GRID.cells.map(|n| n + 1);
    // Of a part that has only both ends one moves, and the other one against it: as a whole, and as a half with its image
    let whole = Symmetry::new(&[], [false; 3]);
    let half = Symmetry::new(&[Turn::mirror(0)], [true, false, false]);
    let reversed = half.with_reversed(vec![[false; 3], [true, false, false]]);
    for (symmetry, kind) in [(whole, 0), (reversed, 1)] {
        let own = symmetry.computed(GRID.cells).map(|n| n + 1);
        let at_end = |node: usize| [0, count[0] - 1].contains(&place(own, node)[0]);
        let nodes: Vec<u32> = (0..own.iter().product::<usize>() as u32)
            .filter(|node| at_end(*node as usize))
            .collect();
        let mut share = vec![[f64::NAN; 3]; own.iter().product()];
        let mut strain = vec![f32::NAN; share.len()];
        for node in &nodes {
            let node = *node as usize;
            let side = if place(own, node)[0] == 0 { 1.0 } else { -1.0 };
            share[node] = [if kind == 0 { side } else { 1.0 }, 2.0 * side, 3.0 * side];
            strain[node] = 5.0;
        }
        let around = Around::new(&GRID, &symmetry, &nodes).unwrap();
        for (node, moved) in around.movement(&share, kind).unwrap().into_iter().enumerate() {
            let x = place(count, node)[0];
            // In the middle both alike
            let side = (6.0 - x as f32).clamp(-1.0, 1.0);
            let along = if kind == 0 { side } else { 1.0 };
            assert_eq!(moved, [along, 2.0 * side, 3.0 * side], "{kind} {node}");
        }
        assert!(around.values(&strain).unwrap().iter().all(|x| *x == 5.0));
    }
}
