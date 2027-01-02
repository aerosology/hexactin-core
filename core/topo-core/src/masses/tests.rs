use super::*;

/// Four nodes at the corners of a square in the plane x = 0, and one that the component does not know
const PLACES: [Vec3; 5] = [
    [0.0, -1.0, -1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, 1.0],
    [5.0, 0.0, 0.0],
];

/// Of 2 at a place beside the nodes
fn carrying() -> Masses {
    let component = Component {
        mass: 2.0,
        at: [3.0, 0.0, 1.0],
        shares: (0..4).map(|node| (node, 3.0)).collect(),
    };
    Masses::new(vec![], &PLACES, &[component]).unwrap()
}

fn on(masses: &Masses, u: &[f64]) -> Vec<f64> {
    masses.on(&Pool::new(), u).unwrap()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[test]
fn a_component_moves_with_its_faces_as_a_rigid_body_does() {
    let masses = carrying();
    for (way, turn, square) in [
        ([1.0, 2.0, 3.0], [0.0; 3], 14.0),
        ([0.0; 3], [0.0, 0.0, 1.0], 9.0),
        ([0.0; 3], [0.0, 1.0, 0.0], 10.0),
        ([0.0; 3], [1.0, 0.0, 0.0], 1.0),
    ] {
        let moved = PLACES.map(|at| {
            let turned = cross(turn, at);
            [0, 1, 2].map(|c| way[c] + turned[c])
        });
        let u = moved.as_flattened();
        // The mass times the square of way + turn × at
        let found = dot(u, &on(&masses, u));
        assert!((found - 2.0 * square).abs() < 1e-12, "{found} {square}");
    }
}

#[test]
fn a_component_pushes_back_as_it_is_moved_and_only_at_its_own_nodes() {
    let masses = carrying();
    let u: Vec<f64> = (0..15).map(|i| f64::from(7 * i * i).sin()).collect();
    let v: Vec<f64> = (0..15).map(|i| f64::from(3 * i * i).cos()).collect();
    let (from_u, from_v) = (on(&masses, &u), on(&masses, &v));
    assert!((dot(&u, &from_v) - dot(&v, &from_u)).abs() < 1e-12 && dot(&u, &from_v).abs() > 0.1);
    assert_eq!(from_u[12..], [0.0; 3]);
}

#[test]
fn a_component_without_nodes_is_refused() {
    let component = |shares| Component {
        mass: 1.0,
        at: [0.0; 3],
        shares,
    };
    for shares in [vec![], vec![(0, 0.0)]] {
        assert!(Masses::new(vec![], &PLACES, &[component(shares)]).is_err());
    }
}
