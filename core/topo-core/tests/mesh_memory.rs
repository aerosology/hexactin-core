//! The estimate of the memory for a free mesh against what the allocator gives out. Alone in its file, because it
//! counts for the whole process.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use topo_core::discretization::{CellKind, Mesh};
use topo_core::job::{CancelWord, Context, Job};
use topo_core::mesh;
use topo_core::opt::Optimization;
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters, Problem};

struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the allocator of the system unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MOST.fetch_max(NOW.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        // SAFETY: the caller keeps the rules of the trait.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size(), Relaxed);
        // SAFETY: as above.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// A box of bricks, each cut into cells with these corners; 8 is the middle, for pyramids.
fn cut_box(cells: [usize; 3], kind: CellKind, cuts: &[&[usize]]) -> Mesh {
    let [nx, ny, nz] = cells;
    let mut mesh = Mesh::default();
    for n in 0..(nx + 1) * (ny + 1) * (nz + 1) {
        let at = [n % (nx + 1), n / (nx + 1) % (ny + 1), n / (nx + 1) / (ny + 1)];
        mesh.points.push(at.map(|x| x as f64));
    }
    let corners = mesh.points.len();
    for c in 0..nx * ny * nz {
        let (i, j, k) = (c % nx, c / nx % ny, c / nx / ny);
        let corner = |[a, b, c]: [usize; 3]| (i + a + (nx + 1) * (j + b + (ny + 1) * (k + c))) as u32;
        let square = [[0, 0], [1, 0], [1, 1], [0, 1]];
        for cut in cuts {
            mesh.kinds.push(kind);
            mesh.nodes.extend(cut.iter().map(|v| match v {
                8 => (corners + c) as u32,
                _ => corner([square[v % 4][0], square[v % 4][1], v / 4]),
            }));
        }
        if kind == CellKind::Pyramid {
            mesh.points.push([i, j, k].map(|x| x as f64 + 0.5));
        }
    }
    mesh
}

fn measured(mesh: &Mesh, filter_radius: f64) -> usize {
    let nodes = mesh.points.len();
    let material = Material {
        young: 1.0,
        poisson: 0.3,
    };
    let mut problem = Problem::new(material, mesh.kinds.len(), nodes).unwrap();
    problem.fixed = mesh.points.iter().flat_map(|x| [x[0] == 0.0; 3]).collect();
    problem.load[3 * nodes - 1] = 1.0;
    let parameters = Parameters {
        volume_fraction: 0.5,
        penalty: 3.0,
        epsilon: 1e-6,
        filter_radius,
        move_limit: 0.02,
        beta_interval: 50,
        beta_max: 128.0,
        max_iterations: 10,
        tolerance: 1e-5,
        max_compliance: None,
        max_displacement: None,
        max_stress: None,
        least_frequency: None,
        conservatism: None,
        bending_modes: false,
        solver_tolerance: None,
    };
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let before = NOW.load(Relaxed);
    MOST.store(before, Relaxed);
    let mut job = Optimization::on_mesh(mesh, problem, parameters, None).unwrap();
    job.step(&cx).unwrap();
    job.step(&cx).unwrap();
    MOST.load(Relaxed) - before
}

#[test]
fn the_estimate_of_the_memory_fits() {
    let hexahedron: &[&[usize]] = &[&[0, 1, 2, 3, 4, 5, 6, 7]];
    let prisms: &[&[usize]] = &[&[0, 1, 2, 4, 5, 6], &[0, 2, 3, 4, 6, 7]];
    let tetrahedra: &[&[usize]] = &[
        &[0, 1, 2, 6],
        &[0, 2, 3, 6],
        &[0, 3, 7, 6],
        &[0, 7, 4, 6],
        &[0, 4, 5, 6],
        &[0, 5, 1, 6],
    ];
    // Around a node in the middle
    let sides = [
        [0, 1, 2, 3],
        [4, 7, 6, 5],
        [0, 4, 5, 1],
        [3, 2, 6, 7],
        [0, 3, 7, 4],
        [1, 5, 6, 2],
    ];
    let pyramids = sides.map(|[a, b, c, d]| [a, b, c, d, 8]);
    let pyramids = &pyramids.each_ref().map(|p| &p[..])[..];
    let mut flat = cut_box([40, 20, 20], CellKind::Tetrahedron, tetrahedra);
    flat.points.iter_mut().for_each(|x| x[2] *= 0.1);
    let mut flat_bricks = cut_box([40, 20, 20], CellKind::Hexahedron, hexahedron);
    flat_bricks.points.iter_mut().for_each(|x| x[2] *= 0.1);
    for (name, mesh) in [
        ("pyramids", cut_box([30, 20, 20], CellKind::Pyramid, pyramids)),
        ("flat tetrahedra", flat),
        ("flat hexahedra", flat_bricks),
        (
            "slender tetrahedra",
            cut_box([1000, 4, 4], CellKind::Tetrahedron, tetrahedra),
        ),
        ("hexahedra", cut_box([40, 20, 20], CellKind::Hexahedron, hexahedron)),
        (
            "shell of hexahedra",
            cut_box([90, 90, 2], CellKind::Hexahedron, hexahedron),
        ),
        ("prisms", cut_box([40, 20, 20], CellKind::Prism, prisms)),
        ("tetrahedra", cut_box([40, 20, 20], CellKind::Tetrahedron, tetrahedra)),
        (
            "plate of tetrahedra",
            cut_box([90, 90, 2], CellKind::Tetrahedron, tetrahedra),
        ),
    ] {
        let (estimate, most) = (mesh::memory(&mesh), measured(&mesh, 6.0));
        println!("{name}: {most} bytes, estimate {estimate}");
        assert!(
            estimate >= most && estimate < most / 10 * 13,
            "{name}: {estimate} {most}"
        );
    }
}
