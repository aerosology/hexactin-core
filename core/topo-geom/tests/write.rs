//! Meshes written to files: read again they are the same, and the cells of a grid are those of the part.

mod support;

use support::*;
use topo_core::discretization::{Grid, Mesh};
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::pool::NativePool;
use topo_geom::place::{cubes, plan, plan_layer};
use topo_geom::{AtNodes, Format, Part, Surface, msh, vtu};

fn on<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn dense(density: &[f32]) -> AtNodes<'_> {
    AtNodes {
        density: Some(density),
        ..AtNodes::default()
    }
}

fn mesh_of(part: &Part) -> &Mesh {
    &part.volume.as_ref().unwrap().mesh
}

/// The numbers of an array in a file of [`vtu`], by its place among the arrays.
fn array(file: &[u8], number: usize) -> Vec<u8> {
    let start = file.windows(16).position(|w| w == b"encoding=\"raw\">\n").unwrap() + 17;
    let mut rest = &file[start..];
    for _ in 0..number {
        let length = u64::from_le_bytes(rest[..8].try_into().unwrap()) as usize;
        rest = &rest[8 + length..];
    }
    let length = u64::from_le_bytes(rest[..8].try_into().unwrap()) as usize;
    rest[8..8 + length].to_vec()
}

fn singles(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
fn every_kind_of_cell_comes_back_the_same() {
    for cut in CUTS {
        // No coordinate is a short decimal number.
        let at = |p: [f64; 3]| [p[0] / 3.0 - 1e-7, (p[1] + 0.1 * p[0]) * 1e3 / 7.0, p[2] / 9.0];
        let part = open("", &bricks([3, 2, 2], cut, false, at)).unwrap();
        let mesh = mesh_of(&part);
        let density: Vec<f32> = (0..mesh.points.len()).map(|n| n as f32 / 100.0).collect();
        let files = on(1, |cx| {
            [
                (Format::Msh, msh(mesh, cx)),
                (Format::Vtu, vtu(mesh, AtNodes::default(), cx)),
                (Format::Vtu, vtu(mesh, dense(&density), cx)),
            ]
        });
        for (format, file) in files {
            let again = open("", &file.unwrap()).unwrap();
            assert_eq!(again.format, format);
            assert_eq!(mesh_of(&again), mesh, "{cut:?} as {format:?}");
            assert_eq!(again.surface, part.surface);
        }
    }
}

#[test]
fn a_cell_has_the_mean_density_of_its_nodes() {
    let part = open("", &bricks([3, 1, 1], Cut::Mixed, false, |p| p)).unwrap();
    let mesh = mesh_of(&part);
    let density: Vec<f32> = mesh.points.iter().map(|p| p[0] as f32).collect();
    let file = on(1, |cx| vtu(mesh, dense(&density), cx)).unwrap();
    assert_eq!(singles(&array(&file, 0)), density);
    let mut rest = mesh.nodes.as_slice();
    let of_cells = singles(&array(&file, 1));
    assert_eq!(of_cells.len(), mesh.kinds.len());
    for (kind, found) in mesh.kinds.iter().zip(of_cells) {
        let (own, others) = rest.split_at(kind.nodes());
        rest = others;
        let sum: f64 = own.iter().map(|n| mesh.points[*n as usize][0]).sum();
        close(f64::from(found), sum / own.len() as f64, 1e-6);
    }
}

/// Each alone and all together, behind which the mesh still is what it was.
#[test]
fn stress_and_displacement_come_with_their_names() {
    let part = open("", &bricks([3, 1, 1], Cut::Mixed, false, |p| p)).unwrap();
    let mesh = mesh_of(&part);
    let numbered =
        |each: usize, from: f32| -> Vec<f32> { (0..each * mesh.points.len()).map(|n| from + n as f32).collect() };
    let [density, stress, displacement] = [numbered(1, 0.5), numbered(1, 1e3), numbered(3, -7.0)];
    let all = AtNodes {
        density: Some(&density),
        stress: Some(&stress),
        displacement: Some(&displacement),
    };
    let computed = AtNodes { density: None, ..all };
    let moved = AtNodes {
        stress: None,
        ..computed
    };
    for (at_nodes, first, lists) in [
        (
            all,
            "<PointData Scalars=\"density\">",
            vec![&density, &stress, &displacement],
        ),
        (
            computed,
            "<PointData Scalars=\"von Mises stress\">",
            vec![&stress, &displacement],
        ),
        (moved, "<PointData>", vec![&displacement]),
    ] {
        let file = on(1, |cx| vtu(mesh, at_nodes, cx)).unwrap();
        for (number, list) in lists.into_iter().enumerate() {
            assert_eq!(&singles(&array(&file, number)), list);
        }
        let text = String::from_utf8_lossy(&file);
        assert!(text.contains(first));
        assert_eq!(text.contains("Name=\"von Mises stress\""), at_nodes.stress.is_some());
        assert_eq!(text.contains("<CellData"), at_nodes.density.is_some());
        assert_eq!(mesh_of(&open("", &file).unwrap()), mesh);
    }
}

fn cylinder_in(unit: f64, cell: f64) -> (Surface, Grid, usize) {
    let shape: Vec<Triangle> = cylinder(5.0 * unit, 8.0 * unit, 48);
    let surface = open("", &text(&shape)).unwrap().surface;
    let plan = on(2, |cx| plan(&surface, cell * unit, &[], false, cx)).unwrap();
    (surface, plan.grid, plan.cells)
}

/// The cubes cover the part, so their volume runs to its own from above, in any unit.
#[test]
fn the_cubes_of_a_part_are_those_that_are_computed() {
    let exact = cylinder_size(5.0, 8.0, 48).0;
    let mut before = f64::MAX;
    for cell in [2.0, 1.0, 0.5, 0.25] {
        let [mm, m] = [1.0, 1e-3].map(|unit| {
            let (surface, grid, count) = cylinder_in(unit, cell);
            let (mesh, nodes) = on(3, |cx| cubes(&surface, &grid, cx)).unwrap();
            assert_eq!(mesh.kinds.len(), count);
            assert_eq!(nodes.len(), mesh.points.len());
            assert!(nodes.is_sorted() && (nodes[nodes.len() - 1] as usize) < grid.node_count());
            assert_eq!(on(1, |cx| cubes(&surface, &grid, cx)).unwrap(), (mesh.clone(), nodes));
            let part = open("", &on(1, |cx| msh(&mesh, cx)).unwrap()).unwrap();
            assert_eq!(mesh_of(&part), &mesh);
            part.report.volume.unwrap() / unit.powi(3)
        });
        close(m, mm, 1e-9);
        assert!(exact < mm && mm < before, "{mm} after {before}");
        before = mm;
    }
    assert!(before < 1.12 * exact, "{before} for {exact}");
}

#[test]
fn a_plane_problem_has_one_layer_as_thick_as_the_part() {
    let surface = open("", &text(&tile(10.0, 4.0, 3.0))).unwrap().surface;
    let plan = on(1, |cx| plan_layer(&surface, 1.0, &[], cx)).unwrap();
    let (mesh, _) = on(1, |cx| cubes(&surface, &plan.grid, cx)).unwrap();
    assert_eq!(mesh.kinds.len(), plan.cells);
    assert!(mesh.kinds.len() < 400, "the hole stays open");
    assert!(mesh.points.iter().all(|p| p[2] == 0.0 || p[2] == 3.0));
}

#[test]
fn what_does_not_fit_is_refused() {
    let part = open("", &bricks([1, 1, 1], Cut::Hexahedra, false, |p| p)).unwrap();
    let refused = |mesh: &Mesh, at_nodes: Option<AtNodes<'_>>| {
        for file in on(1, |cx| [msh(mesh, cx), vtu(mesh, at_nodes.unwrap_or_default(), cx)])
            .into_iter()
            .skip(at_nodes.map_or(0, |_| 1))
        {
            assert!(matches!(file, Err(JobError::BadInput(_))));
        }
    };
    let few = Some(&[1.0; 8][..]);
    refused(mesh_of(&part), Some(dense(&[1.0; 7])));
    refused(
        mesh_of(&part),
        Some(AtNodes {
            stress: Some(&[1.0; 9]),
            ..AtNodes::default()
        }),
    );
    refused(
        mesh_of(&part),
        Some(AtNodes {
            displacement: few,
            ..AtNodes::default()
        }),
    );
    let mut mesh = mesh_of(&part).clone();
    mesh.nodes[3] = 8;
    refused(&mesh, None);
    mesh.nodes.pop();
    refused(&mesh, None);
    let mut mesh = mesh_of(&part).clone();
    mesh.points[1][2] = f64::NAN;
    refused(&mesh, None);
    refused(&Mesh::default(), None);

    let (surface, grid, _) = cylinder_in(1.0, 1.0);
    let (mut half, mut beside) = (grid, grid);
    half.cells[0] /= 2;
    beside.origin[1] += 50.0;
    for grid in [half, beside] {
        let refused = on(1, |cx| cubes(&surface, &grid, cx)).unwrap_err();
        assert!(refused.to_string().contains("beyond the grid"), "{refused}");
    }
}
