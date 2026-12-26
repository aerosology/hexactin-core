//! Mesh files as Gmsh, VTK and meshio write them (tests/files/make.py), and small ones written here.

mod support;

use support::*;
use topo_core::discretization::{CellKind, Mesh};
use topo_geom::{Format, Members, Part, Volume};

/// From tetrahedra of its first node, for flat sides. Positive in the node order of `Mesh`.
fn volumes(mesh: &Mesh) -> Vec<f64> {
    let mut start = 0;
    mesh.kinds
        .iter()
        .map(|kind| {
            let n = &mesh.nodes[start..start + kind.nodes()];
            start += kind.nodes();
            let p = |i: usize| mesh.points[n[i] as usize];
            let tetrahedra: &[[usize; 4]] = match kind {
                CellKind::Tetrahedron => &[[0, 1, 2, 3]],
                CellKind::Pyramid => &[[0, 1, 2, 4], [0, 2, 3, 4]],
                CellKind::Prism => &[[0, 1, 2, 5], [0, 1, 5, 4], [0, 4, 5, 3]],
                CellKind::Hexahedron => &[
                    [0, 1, 2, 6],
                    [0, 2, 3, 6],
                    [0, 3, 7, 6],
                    [0, 7, 4, 6],
                    [0, 4, 5, 6],
                    [0, 5, 1, 6],
                ],
            };
            let six: f64 = tetrahedra
                .iter()
                .map(|t| {
                    let [a, b, c] = [1, 2, 3].map(|i| [0, 1, 2].map(|d| p(t[i])[d] - p(t[0])[d]));
                    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                        + a[2] * (b[0] * c[1] - b[1] * c[0])
                })
                .sum();
            six / 6.0
        })
        .collect()
}

fn members<'a>(volume: &'a Volume, name: &str) -> Vec<&'a Members> {
    let named = volume.groups.iter().filter(|g| g.name == name);
    named.map(|g| &g.members).collect()
}

fn cells<'a>(volume: &'a Volume, name: &str) -> &'a [u32] {
    let list = members(volume, name)
        .into_iter()
        .find_map(|m| if let Members::Cells(c) = m { Some(c) } else { None });
    list.unwrap_or_else(|| panic!("no cells named {name}"))
}

fn triangles<'a>(volume: &'a Volume, name: &str) -> &'a [u32] {
    let list = members(volume, name)
        .into_iter()
        .find_map(|m| if let Members::Triangles(c) = m { Some(c) } else { None });
    list.unwrap_or_else(|| panic!("no triangles named {name}"))
}

fn nodes<'a>(volume: &'a Volume, name: &str) -> &'a [u32] {
    let list = members(volume, name)
        .into_iter()
        .find_map(|m| if let Members::Nodes(c) = m { Some(c) } else { None });
    list.unwrap_or_else(|| panic!("no nodes named {name}"))
}

/// What holds for every mesh: the surface is closed, faces outward and leads back to the cells.
#[track_caller]
fn sound<'a>(part: &'a Part, name: &str) -> &'a Volume {
    let volume = part.volume.as_ref().unwrap();
    let own = volumes(&volume.mesh);
    assert!(own.iter().all(|v| *v > 0.0), "{name}: {own:?}");
    close(part.report.volume.expect(name), own.iter().sum(), 1e-6);
    assert_eq!((part.report.turned, part.report.dropped), (0, 0));
    for (point, node) in part.surface.points.iter().zip(&volume.node_of_point) {
        assert_eq!(*point, volume.mesh.points[*node as usize]);
    }
    let count = part.surface.triangles.len();
    assert_eq!(
        (volume.cell_of_triangle.len(), volume.side_of_triangle.len()),
        (count, count)
    );
    let starts: Vec<usize> = volume
        .mesh
        .kinds
        .iter()
        .scan(0, |at, k| {
            *at += k.nodes();
            Some(*at - k.nodes())
        })
        .collect();
    for (t, cell) in part.surface.triangles.iter().zip(&volume.cell_of_triangle) {
        let start = starts[*cell as usize];
        let own = &volume.mesh.nodes[start..start + volume.mesh.kinds[*cell as usize].nodes()];
        assert!(t.iter().all(|p| own.contains(&volume.node_of_point[*p as usize])));
    }
    halves_together(part);
    volume
}

/// Both halves of a side lie in the same face, however small the angle.
#[track_caller]
fn halves_together(part: &Part) {
    let sides = &part.volume.as_ref().unwrap().side_of_triangle;
    let faces = part.faces(0.001).unwrap().of_triangle;
    for t in 1..sides.len() {
        assert!(sides[t] != sides[t - 1] || faces[t] == faces[t - 1]);
    }
}

#[test]
fn a_bent_side_stays_one_face() {
    let text = abaqus("").replace("80, 0, 1, 1", "80, 0, 1, 1.4");
    let part = open("", text.as_bytes()).unwrap();
    assert_eq!(part.report.max[2], 1.4);
    halves_together(&part);
    assert_eq!(part.faces(30.0).unwrap().areas.len(), 6);
}

/// Two cubes side by side from x = 0 to 2, meshed by Gmsh.
#[test]
fn files_of_gmsh_keep_their_cells_and_groups() {
    use CellKind::*;
    let versions = ["22-binary.msh", "22-text.msh", "41-binary.msh", "41-text.msh"];
    for (stem, kinds) in [("tet", vec![Tetrahedron]), ("hex-prism", vec![Hexahedron, Prism])] {
        let mut first: Option<Mesh> = None;
        for version in versions {
            let name = format!("{stem}-{version}");
            let part = open("", &file(&name)).unwrap();
            assert_eq!(part.format, Format::Msh);
            let volume = sound(&part, &name);
            check_two_cubes(&part, volume, ["clamped", "solid part", "last"]);
            let corners = nodes(volume, "corners");
            assert_eq!(corners.len(), 4);
            assert!(corners.iter().all(|n| volume.mesh.points[*n as usize][0] == 2.0));
            assert!(kinds.iter().all(|k| volume.mesh.kinds.contains(k)));
            match &first {
                None => first = Some(volume.mesh.clone()),
                Some(first) => {
                    assert_eq!(first.kinds, volume.mesh.kinds, "{name}");
                    let apart = first.points.iter().zip(&volume.mesh.points);
                    assert!(
                        apart
                            .into_iter()
                            .all(|(a, b)| (0..3).all(|d| (a[d] - b[d]).abs() < 1e-9))
                    );
                }
            }
        }
    }
}

#[track_caller]
fn check_two_cubes(part: &Part, volume: &Volume, [clamped, solid, last]: [&str; 3]) {
    close(part.report.volume.unwrap(), 2.0, 1e-6);
    close(part.report.area, 10.0, 1e-6);
    assert_eq!((part.report.bodies, part.faces(30.0).unwrap().areas.len()), (1, 6));
    let own = volumes(&volume.mesh);
    let sum = |list: &[u32]| list.iter().map(|c| own[*c as usize]).sum::<f64>();
    assert_eq!(cells(volume, solid).len(), volume.mesh.kinds.len());
    close(sum(cells(volume, last)), 1.0, 1e-6);
    let clamped = triangles(volume, clamped);
    let corners = clamped.iter().flat_map(|t| part.surface.triangles[*t as usize]);
    assert!(corners.into_iter().all(|p| part.surface.points[p as usize][0] == 0.0));
    let faces = part.faces(30.0).unwrap();
    let face = faces.of_triangle[clamped[0] as usize];
    let all: Vec<u32> = (0..faces.of_triangle.len() as u32)
        .filter(|t| faces.of_triangle[*t as usize] == face)
        .collect();
    assert_eq!(clamped, all, "the group is the whole face at x = 0");
}

#[test]
fn abaqus_files_keep_their_cells_and_sets() {
    for stem in ["tet", "hex-prism"] {
        let part = open("", &file(&format!("{stem}.inp"))).unwrap();
        assert_eq!(part.format, Format::Inp);
        let volume = sound(&part, stem);
        check_two_cubes(&part, volume, ["clamped", "solid_part", "last"]);
        assert_eq!(nodes(volume, "corners").len(), 4);
    }
}

#[test]
fn nastran_files_keep_their_cells_and_properties() {
    for stem in ["tet", "hex-prism"] {
        let part = open("", &file(&format!("{stem}.bdf"))).unwrap();
        assert_eq!(part.format, Format::Bdf);
        let volume = sound(&part, stem);
        close(part.report.volume.unwrap(), 2.0, 1e-6);
        close(part.report.area, 10.0, 1e-6);
        let own = volumes(&volume.mesh);
        close(
            cells(volume, "property 2").iter().map(|c| own[*c as usize]).sum(),
            1.0,
            1e-6,
        );
    }
}

/// One cell of each kind and a second tetrahedron.
#[test]
fn all_four_kinds_of_cells_come_out_of_every_vtk_file() {
    use CellKind::*;
    let mut names: Vec<String> = Vec::new();
    for end in [
        "text",
        "base64",
        "base64-zlib",
        "appended-raw",
        "appended-raw-zlib",
        "appended-base64",
        "appended-base64-zlib",
        "meshio",
    ] {
        names.push(format!("mixed-{end}.vtu"));
    }
    for end in ["4-text", "4-binary", "5-text", "5-binary"] {
        names.push(format!("mixed-{end}.vtk"));
    }
    names.push("mixed-meshio.bdf".into());
    for name in &names {
        let part = open("", &file(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let volume = sound(&part, name);
        assert_eq!(
            volume.mesh.kinds,
            [Hexahedron, Prism, Pyramid, Tetrahedron, Tetrahedron],
            "{name}"
        );
        close(part.report.volume.unwrap(), 13.0 / 6.0, 1e-12);
        // The last node belongs to no cell. It keeps its number, but is not part of the surface.
        assert_eq!((volume.mesh.points.len(), part.surface.points.len()), (13, 12));
        assert_eq!(part.report.min, [0.0; 3]);
        if name.ends_with("bdf") {
            continue;
        }
        assert_eq!(cells(volume, "material 1"), [0, 1]);
        assert_eq!(cells(volume, "material 2"), [2, 3, 4]);
        assert!(
            volume.groups.iter().all(|g| g.name.starts_with("material")),
            "{name}: numbers with fractions are no groups"
        );
        if !name.contains("meshio") {
            assert_eq!(triangles(volume, "material 5").len(), 2);
        }
    }
}

const CUBE: [[f64; 3]; 8] = [
    [0., 0., 0.],
    [1., 0., 0.],
    [1., 1., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [1., 0., 1.],
    [1., 1., 1.],
    [0., 1., 1.],
];

fn abaqus(rest: &str) -> String {
    let nodes: String = CUBE
        .iter()
        .enumerate()
        .map(|(i, p)| format!("{}, {}, {}, {}\n", 10 * i + 10, p[0], p[1], p[2]))
        .collect();
    format!(
        "** a cube\n*Heading\n any text\n*Node\n{nodes}*Element, type=C3D8R, elset=Eall\n7, 10,20,30,40,\n 50,60,70,80\n{rest}"
    )
}

#[test]
fn abaqus_surfaces_and_sets_of_sets_are_understood() {
    let text = abaqus(
        "*Nset, nset=Low, generate\n10, 40, 10\n*Nset, nset=Both\nlow, 80\n*Elset, elset=_top_S2, internal\n7\n\
         *Surface, type=ELEMENT, name=Top\n_top_S2, S2\n*Surface, name=Side\nPart-1.7, S4\n*Material, name=Steel\n*Elastic\n210000, 0.3\n",
    );
    let part = open("cube.inp", text.as_bytes()).unwrap();
    let volume = sound(&part, "cube");
    assert_eq!(nodes(volume, "Low"), [0, 1, 2, 3]);
    assert_eq!(nodes(volume, "Both"), [0, 1, 2, 3, 7]);
    for (name, axis) in [("Top", 2), ("Side", 0)] {
        let list = triangles(volume, name);
        assert_eq!(list.len(), 2);
        let mut points = list.iter().flat_map(|t| part.surface.triangles[*t as usize]);
        assert!(points.all(|p| part.surface.points[p as usize][axis] == 1.0));
    }
    let names: Vec<&str> = volume.groups.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(
        names,
        ["Eall", "Both", "Low", "Top", "Side"],
        "sets a program made for itself stay hidden"
    );
}

#[test]
fn a_mirrored_cell_is_turned() {
    // The base is clockwise as seen from inside.
    let text = abaqus("")
        .replace("10,20,30,40", "10,40,30,20")
        .replace("50,60,70,80", "50,80,70,60");
    let part = open("", text.as_bytes()).unwrap();
    sound(&part, "mirrored");
    close(part.report.volume.unwrap(), 1.0, 1e-12);
    // Its side 4 is counted as in the file.
    let text = text + "*Surface, name=Side\n7, S4\n";
    let part = open("", text.as_bytes()).unwrap();
    let list = triangles(part.volume.as_ref().unwrap(), "Side").to_vec();
    let mut points = list.iter().flat_map(|t| part.surface.triangles[*t as usize]);
    assert!(points.all(|p| part.surface.points[p as usize][0] == 0.0 || part.surface.points[p as usize][1] == 1.0));
}

#[test]
fn nastran_reads_all_widths_and_its_short_numbers() {
    let mut text = String::from("SOL 101\nCEND\nTITLE = GRID\nBEGIN BULK\n$ a comment\n");
    text += "CHEXA,3,5,10,20,30,40,50,60\n,70,80\nPSOLID,5,1\n";
    for (i, p) in CUBE.iter().enumerate() {
        let id = 10 * i + 10;
        let n = p.map(|x| if x == 1.0 { "1.0+3" } else { "0." });
        text += &match i % 4 {
            0 => format!("GRID,{id},,{},{},{}\n", n[0], n[1], n[2]),
            1 => format!("GRID    {id:<8}        {:<8}{:<8}{:<8}\n", n[0], n[1], n[2]),
            2 => format!("GRID\t{id}\t\t{}\t{}\t{}\r\n", n[0], n[1], n[2]),
            _ => format!(
                "GRID*   {id:<16}{:<16}{:<16}{:<16}*\n*       {:<16}\n",
                "", n[0], n[1], n[2]
            ),
        };
    }
    let part = open("cube.nas", (text.clone() + "ENDDATA\nGRID,10").as_bytes()).unwrap();
    let volume = sound(&part, "nastran");
    assert_eq!(part.report.max, [1000.0; 3]);
    assert_eq!(cells(volume, "property 5"), [0]);
    let what = refusal("", (text.clone() + "GRID,90,4,0.,0.,0.\n").as_bytes());
    assert!(
        what.contains("coordinate system") && what.starts_with("line "),
        "{what}"
    );
    let what = refusal("", text.replace("70,80", "70,80,90").as_bytes());
    assert!(what.contains("first order"), "{what}");
}

#[test]
fn what_cannot_be_computed_is_refused_with_its_reason() {
    for (name, bytes, reason) in [
        ("tet-quadratic.msh", file("tet-quadratic.msh"), "first order"),
        ("mixed-lz4.vtu", file("mixed-lz4.vtu"), "vtkLZ4DataCompressor"),
        (
            "twice",
            abaqus("*Element, type=C3D8\n8, 10,20,30,40,50,60,70,80\n").into_bytes(),
            "overlap",
        ),
        ("flat", abaqus("").replace(", 1\n", ", 0\n").into_bytes(), "no volume"),
        (
            "missing node",
            abaqus("").replace("70,80", "70,99").into_bytes(),
            "node 99",
        ),
        ("same node", abaqus("*Node\n10, 0, 0, 0\n").into_bytes(), "twice"),
        (
            "shells",
            abaqus("")
                .replace("C3D8R", "S4")
                .replace(",\n 50,60,70,80", "")
                .into_bytes(),
            "no tetrahedra",
        ),
        ("old", b"$MeshFormat\n4 0 8\n$EndMeshFormat\n".to_vec(), "4.1 or 2.2"),
        (
            "collapsed",
            abaqus("")
                .replace("10,20,30,40,\n 50,60,70,80", "10,20,30,30,\n 50,60,70,70")
                .into_bytes(),
            "uses a node twice",
        ),
        (
            "two instances",
            abaqus("*Instance, name=a, part=p\n*End Instance\n*Instance, name=b, part=p\n5, 0, 0\n").into_bytes(),
            "*INSTANCE",
        ),
        ("part.step", b"ISO-10303-21;\nHEADER;".to_vec(), "STEP"),
        ("mesh.h5", b"\x89HDF\r\n\x1a\n\0\0".to_vec(), "HDF5"),
        ("notes.txt", b"GRIPS\nand other words".to_vec(), "neither"),
    ] {
        let what = refusal(name, &bytes);
        assert!(what.contains(reason), "{name}: {what}");
    }
}

/// As Abaqus/CAE writes it: a rigid tool and the assembly have a node 1 of their own, for a reference point.
#[test]
fn a_rigid_tool_beside_the_part_is_no_second_mesh() {
    let mesh = abaqus("*Nset, nset=First\n10, 20\n");
    let mesh = mesh.strip_prefix("** a cube\n*Heading\n any text\n").unwrap();
    let tool = "*Node\n10, 5., 5., 5.\n*Nset, nset=Tool-Ref\n10\n";
    let rest = "*Node\n10, 9., 9., 9.\n*Nset, nset=Point\n10\n*Nset, nset=Points, generate\n10, 40, 10\n\
                *Nset, nset=Of-Part, instance=Cube-1\n30, 40\n*Nset, nset=Of-Tool, instance=TOOL-1\n10\n\
                *Nset, nset=Dotted\nCube-1.50, Tool-1.10\n*End Assembly\n*Material, name=Steel\n";
    let in_parts = format!(
        "*Part, name=Tool\n{tool}*End Part\n*Part, name=Cube\n{mesh}*End Part\n*Assembly, name=Assembly\n\
         *Instance, name=Tool-1, part=Tool\n0., 0., 3.\n*End Instance\n*Instance, name=Cube-1, part=Cube\n*End Instance\n{rest}"
    );
    let in_instances = format!(
        "*Part, name=Cube\n*End Part\n*Part, name=Tool\n*End Part\n*Assembly, name=Assembly\n\
         *Instance, name=Cube-1, part=Cube\n{mesh}*End Instance\n*Instance, name=Tool-1, part=Tool\n{tool}*End Instance\n{rest}"
    );
    for text in [in_parts, in_instances] {
        let part = open("", text.as_bytes()).unwrap();
        let volume = sound(&part, "with a tool");
        assert_eq!(volume.mesh.points.len(), 8);
        assert_eq!(nodes(volume, "First"), [0, 1]);
        assert_eq!(nodes(volume, "Of-Part"), [2, 3]);
        assert_eq!(nodes(volume, "Dotted"), [4]);
        let names: Vec<&str> = volume.groups.iter().map(|g| g.name.as_str()).collect();
        assert_eq!(names, ["Eall", "Dotted", "First", "Of-Part"]);
        // Two instances of the part with the mesh are still two parts.
        let twice = text.replace(
            "*End Assembly",
            "*Instance, name=Cube-2, part=Cube\n5., 0., 0.\n*End Instance\n*End Assembly",
        );
        if text.contains("Instance, name=Cube-1, part=Cube\n*End") {
            assert!(refusal("", twice.as_bytes()).contains("*INSTANCE"));
        }
    }
}

#[test]
fn a_range_far_longer_than_the_file_costs_nothing() {
    let text = abaqus(
        "*Node\n4000000000, 5, 5, 5\n*Nset, nset=All, generate\n1, 4000000000\n*Nset, nset=Some, generate\n20, 4000000000, 20\n",
    );
    let start = std::time::Instant::now();
    let part = open("", text.as_bytes()).unwrap();
    assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
    let volume = part.volume.as_ref().unwrap();
    assert_eq!(nodes(volume, "All"), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(nodes(volume, "Some"), [1, 3, 5, 7, 8]);
}

/// A polygon or a line may have any number of points, also in compressed data.
#[test]
fn a_long_line_beside_a_cell_is_skipped() {
    let points: Vec<u8> = (0..300)
        .flat_map(|i| CUBE.get(i).map_or([i as f64, 0.0, 0.0], |p| p.map(f64::from)))
        .flat_map(|x| (x as f32).to_le_bytes())
        .collect();
    let nodes: Vec<u8> = (0..8u32).chain(0..300).flat_map(u32::to_le_bytes).collect();
    let ends: Vec<u8> = [8u32, 308].into_iter().flat_map(u32::to_le_bytes).collect();
    let (mut data, mut offsets) = (Vec::new(), Vec::new());
    for array in [points, nodes, ends, vec![12, 4]] {
        offsets.push(data.len());
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&array, 6);
        for n in [1, array.len(), 0, packed.len()] {
            data.extend((n as u32).to_le_bytes());
        }
        data.extend(packed);
    }
    let array = |i: usize, kind: &str, name: &str| {
        format!(
            r#"<DataArray type="{kind}" Name="{name}" format="appended" offset="{}"/>"#,
            offsets[i]
        )
    };
    let mut bytes = format!(
        r#"<VTKFile type="UnstructuredGrid" compressor="vtkZLibDataCompressor"><UnstructuredGrid>
        <Piece NumberOfPoints="0" NumberOfCells="0"/><Piece NumberOfPoints="300" NumberOfCells="2"><Points>{}</Points><Cells>{}{}{}</Cells></Piece>
        </UnstructuredGrid><AppendedData encoding="raw">_"#,
        array(0, "Float32", "Points"),
        array(1, "UInt32", "connectivity"),
        array(2, "UInt32", "offsets"),
        array(3, "UInt8", "types"),
    )
    .into_bytes();
    bytes.extend(data);
    bytes.extend(b"</AppendedData></VTKFile>");
    let part = open("", &bytes).unwrap();
    assert_eq!(part.volume.unwrap().mesh.kinds, [CellKind::Hexahedron]);
}

#[test]
fn nodes_in_two_sections_of_an_old_gmsh_file_keep_their_places() {
    let text = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n2\n1 9 9 9\n2 0 0 0\n$EndNodes\n$Nodes\n3\n3 2 0 0\n4 0 2 0\n5 0 0 2\n$EndNodes\n\
                $Elements\n1\n1 4 2 1 1 2 3 4 5\n$EndElements\n";
    let part = open("", text.as_bytes()).unwrap();
    close(part.report.volume.unwrap(), 8.0 / 6.0, 1e-12);
}

#[test]
fn a_group_seen_from_the_other_side_keeps_its_name() {
    let text = String::from_utf8(file("tet-41-text.msh")).unwrap();
    let line = text
        .lines()
        .find(|l| l.contains(" 1 9 ") && l.starts_with(|c: char| c.is_ascii_digit()))
        .unwrap();
    let other = text.replacen(line, &line.replacen(" 1 9 ", " 1 -9 ", 1), 1);
    assert_ne!(text, other);
    let [a, b] = [text, other].map(|t| open("", t.as_bytes()).unwrap().volume.unwrap().groups);
    assert_eq!(a, b);
}

#[test]
fn a_mesh_far_from_the_origin_keeps_its_faces() {
    for far in [0.0, 1e3, 3e5, 1e7] {
        let x = [far, far + 10.0];
        let text = format!(
            "*NODE\n1, {0}, 0, 0\n2, {1}, 0, 0\n3, {0}, 10, 0\n4, {0}, 0, 1\n*ELEMENT, TYPE=C3D4\n1, 1, 2, 3, 4\n",
            x[0], x[1]
        );
        assert_eq!(open("", text.as_bytes()).unwrap().faces(30.0).unwrap().areas.len(), 4);
    }
}

fn grid(n: usize, scale: f64) -> String {
    let mut out = String::from("*NODE\n");
    let m = n + 1;
    for i in 0..m * m * m {
        let p = [i % m, i / m % m, i / m / m].map(|x| x as f64 / n as f64 * scale);
        out += &format!("{}, {:e}, {:e}, {:e}\n", i + 1, p[0], p[1], p[2]);
    }
    out += "*ELEMENT, TYPE=C3D8\n";
    for c in 0..n * n * n {
        let a = c % n + m * (c / n % n) + m * m * (c / n / n) + 1;
        let b = a + m * m;
        out += &format!(
            "{}, {a}, {}, {}, {}, {b}, {}, {}, {}\n",
            c + 1,
            a + 1,
            a + m + 1,
            a + m,
            b + 1,
            b + m + 1,
            b + m
        );
    }
    out
}

#[test]
fn a_finer_mesh_in_other_units_is_the_same_cube() {
    for (n, scale) in [(1, 1.0), (3, 1e-3), (12, 25.4)] {
        let part = open("", grid(n, scale).as_bytes()).unwrap();
        sound(&part, "grid");
        close(part.report.volume.unwrap(), scale.powi(3), 1e-9);
        close(part.report.area, 6.0 * scale * scale, 1e-9);
        assert_eq!(
            (part.surface.triangles.len(), part.faces(30.0).unwrap().areas.len()),
            (12 * n * n, 6)
        );
    }
}

/// `cargo test --release -p topo-geom -- --ignored --nocapture speed`
#[test]
#[ignore = "a measurement; run it alone and in release"]
fn speed() {
    let bytes = grid(90, 1.0);
    let start = std::time::Instant::now();
    let part = open("", bytes.as_bytes()).unwrap();
    println!(
        "{} cells: read {:?}",
        part.volume.unwrap().mesh.kinds.len(),
        start.elapsed()
    );
}
