use super::*;
use crate::finished::with_material;

const SIZE: [f64; 3] = [1.0, 2.0, 0.5];
const YOUNG: f64 = 1000.0;
const COUNT: [usize; 3] = [3; 3];

/// Two cells along each axis
fn grid() -> Grid {
    Grid {
        cells: [2; 3],
        size: SIZE,
        origin: [0.0; 3],
    }
}

/// Of each node, moved by `of` its place
fn moved(of: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<f64> {
    let at = |node| {
        let at = place(COUNT, node);
        [0, 1, 2].map(|d| at[d] as f64 * SIZE[d])
    };
    (0..27).flat_map(|node| of(at(node))).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Under pressure along x, that shortens it by 1 %, and the nodes that it has
fn pressed(filled: &[[f64; 8]], poisson: f64) -> (StressForces, Vec<u32>) {
    let (cells, nodes) = with_material(&grid(), filled).unwrap();
    let own = |node: usize| nodes.iter().position(|one| *one as usize == node).unwrap() as u32;
    let under_load = moved(|[x, ..]| [-0.01 * x, 0.0, 0.0]);
    let material = Material { young: YOUNG, poisson };
    let forces = StressForces::new(
        &Pool::new(),
        &grid(),
        material,
        filled,
        &under_load,
        cells,
        (&own, nodes.len()),
    );
    (forces.unwrap(), nodes)
}

fn work(forces: &StressForces, u: &[f64]) -> f64 {
    dot(u, &forces.on(&Pool::new(), u).unwrap())
}

fn excess(forces: &StressForces, u: &[f64]) -> f64 {
    dot(u, &forces.excess_on(&Pool::new(), u).unwrap())
}

#[track_caller]
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6 * b.abs().max(1.0), "{a} {b}");
}

/// Shares that differ within each cell
fn uneven() -> [[f64; 8]; 8] {
    const SHARES: [f64; 8] = [1.0, 0.0, 0.3, 0.7, 0.0, 1.0, 1.0, 0.2];
    std::array::from_fn(|cell| std::array::from_fn(|q| SHARES[(cell + q) % 8]))
}

#[test]
fn what_is_under_pressure_is_pushed_aside_by_the_stress_and_the_volume_of_material() {
    let tilted = moved(|[x, ..]| [0.0, 0.1 * x, 0.0]);
    for share in [1.0, 0.25] {
        // A stress of 10 over a volume of 8, times the square of the slope
        close(work(&pressed(&[[share; 8]; 8], 0.0).0, &tilted), 0.8 * share);
    }
    let across = moved(|[_, y, _]| [0.0, 0.0, 0.1 * y]);
    close(work(&pressed(&[[1.0; 8]; 8], 0.0).0, &across), 0.0);
}

#[test]
fn a_cell_without_material_pushes_nothing() {
    let filled = std::array::from_fn::<_, 8, _>(|cell| [if cell < 4 { 0.0 } else { 1.0 }; 8]);
    let (forces, nodes) = pressed(&filled, 0.0);
    assert_eq!(nodes, (9..27).collect::<Vec<u32>>());
    close(work(&forces, &moved(|[x, ..]| [0.0, 0.1 * x, 0.0])[27..]), 0.4);
}

#[test]
fn the_strain_is_that_of_a_stretched_bar_and_none_where_it_only_turns() {
    let filled = uneven().map(|cell| cell.map(|share| share.max(0.1)));
    let (forces, _) = pressed(&filled, 0.3);
    let strain = |u: Vec<f64>| forces.strain_at(&Pool::new(), &u, |_| [None; 3]).unwrap();
    // The sides do not move, so it is 2/3 of the stretching.
    for strain in strain(moved(|[x, ..]| [0.03 * x, 0.0, 0.0])) {
        close(f64::from(strain), 0.02);
    }
    for strain in strain(moved(|[x, y, _]| [-0.1 * y, 0.1 * x, 0.0])) {
        close(f64::from(strain), 0.0);
    }
}

#[test]
fn cells_are_too_stiff_only_where_they_bend() {
    let stretched = moved(|[x, y, z]| [0.1 * x + 0.2 * y, 0.3 * z - 0.1 * y, 0.05 * x + 0.1 * z]);
    for filled in [[[1.0; 8]; 8], uneven()] {
        close(excess(&pressed(&filled, 0.3).0, &stretched), 0.0);
    }
    let bent = moved(|[x, _, z]| [(x - 1.0) * (z - 0.5), 0.0, 0.0]);
    // The shear x - 1, of which each of the 8 cells of volume 1 could take away what varies in it: 1/12
    close(excess(&pressed(&[[1.0; 8]; 8], 0.0).0, &bent), YOUNG / 2.0 * 8.0 / 12.0);
    // The same with the way to the side that a beam has
    let beam = moved(|[x, _, z]| [(x - 1.0) * (z - 0.5), 0.0, -(x - 1.0).powi(2) / 2.0]);
    close(excess(&pressed(&[[1.0; 8]; 8], 0.0).0, &beam), YOUNG / 2.0 * 8.0 / 12.0);
    // Only the share that is everywhere in a cell
    let thin = [[0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]; 8];
    close(excess(&pressed(&thin, 0.0).0, &bent), 0.2 * YOUNG / 2.0 * 8.0 / 12.0);
}

#[test]
fn what_cells_are_too_stiff_by_is_never_more_than_all_their_energy() {
    let material = Material {
        young: YOUNG,
        poisson: 0.3,
    };
    let (lambda, mu) = lame(material);
    let gradients: [_; 8] = std::array::from_fn(|q| slopes(SIZE, q));
    let filled = [[1.0; 8]; 8];
    let (forces, _) = pressed(&filled, 0.3);
    let mut state = 1u64;
    let mut random = || {
        state = state * 48_271 % 2_147_483_647;
        state as f64 / 2_147_483_647.0 - 0.5
    };
    let (mut least, mut most) = (f64::INFINITY, 0.0f64);
    for _ in 0..100 {
        let u: Vec<f64> = (0..81).map(|_| random()).collect();
        let mut energy = 0.0;
        for cell in 0..8 {
            let own = super::super::corners([2; 3], cell).map(|node| [0, 1, 2].map(|c| u[3 * node + c]));
            for gradient in &gradients {
                let e = strain(derive(gradient, &own));
                let squares = e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + 2.0 * (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]);
                energy += (lambda * (e[0] + e[1] + e[2]).powi(2) + 2.0 * mu * squares) / 8.0;
            }
        }
        let share = excess(&forces, &u) / energy;
        (least, most) = (least.min(share), most.max(share));
    }
    assert!(least > 0.05 && most < 1.0, "{least} {most}");
}
