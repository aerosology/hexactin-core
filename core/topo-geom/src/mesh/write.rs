//! Meshes as files that [`msh`](super::msh) and [`vtu`](super::vtu) read again, coordinates bit for bit.

use crate::memory::{CHUNK, append, make_room};
use crate::scan::{bad, usable};
use std::io::Write as _;
use topo_core::discretization::{CellKind, Mesh};
use topo_core::job::{Context, JobError};

/// The nodes of each cell. Refuses what could not be read again, as the mesh may come from the page.
fn cells(mesh: &Mesh) -> Result<impl Iterator<Item = (CellKind, &[u32])>, JobError> {
    let listed: usize = mesh.kinds.iter().map(|k| k.nodes()).sum();
    if listed != mesh.nodes.len() || mesh.nodes.iter().any(|n| *n as usize >= mesh.points.len()) {
        return bad("the cells of the mesh do not fit its nodes");
    }
    if mesh.kinds.is_empty() || !mesh.points.as_flattened().iter().all(|x| usable(*x)) {
        return bad("the mesh has no cells, or a coordinate that is not a usable number");
    }
    let mut rest = mesh.nodes.as_slice();
    Ok(mesh.kinds.iter().map(move |kind| {
        let (own, others) = rest.split_at(kind.nodes());
        rest = others;
        (*kind, own)
    }))
}

/// Calls `put` with every item and a place for its bytes, which then go to the end of `out`.
fn each<T>(
    out: &mut Vec<u8>,
    items: impl Iterator<Item = T>,
    cx: &Context<'_>,
    mut put: impl FnMut(&mut Vec<u8>, T) -> std::io::Result<()>,
) -> Result<(), JobError> {
    let mut own = Vec::new();
    for (i, item) in items.enumerate() {
        if i % CHUNK == 0 {
            cx.check_cancelled()?;
        }
        own.clear();
        put(&mut own, item).expect("a list takes all bytes");
        append(out, &own)?;
    }
    Ok(())
}

/// Gmsh 2.2 as text.
pub fn msh(mesh: &Mesh, cx: &Context<'_>) -> Result<Vec<u8>, JobError> {
    let cells = cells(mesh)?;
    let mut out = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", mesh.points.len()).into_bytes();
    each(&mut out, (1..).zip(&mesh.points), cx, |out, (i, [x, y, z])| {
        writeln!(out, "{i} {x} {y} {z}")
    })?;
    append(
        &mut out,
        format!("$EndNodes\n$Elements\n{}\n", mesh.kinds.len()).as_bytes(),
    )?;
    each(&mut out, (1..).zip(cells), cx, |out, (i, (kind, nodes))| {
        let number = match kind {
            CellKind::Tetrahedron => 4,
            CellKind::Hexahedron => 5,
            CellKind::Prism => 6,
            CellKind::Pyramid => 7,
        };
        // Two tags: the physical group and the volume
        write!(out, "{i} {number} 2 1 1")?;
        nodes.iter().try_for_each(|n| write!(out, " {}", n + 1))?;
        writeln!(out)
    })?;
    append(&mut out, b"$EndElements\n")?;
    Ok(out)
}

/// What is known at the nodes of a mesh.
#[derive(Clone, Copy, Debug, Default)]
pub struct AtNodes<'a> {
    pub density: Option<&'a [f32]>,
    /// Von Mises
    pub stress: Option<&'a [f32]>,
    /// x, y, z of each node
    pub displacement: Option<&'a [f32]>,
}

/// VTK in XML, its arrays appended as they are in memory. The density is written for each cell as well, as the mean of its
/// nodes.
pub fn vtu(mesh: &Mesh, at_nodes: AtNodes<'_>, cx: &Context<'_>) -> Result<Vec<u8>, JobError> {
    let (points, count) = (mesh.points.len(), mesh.kinds.len());
    let AtNodes {
        density,
        stress,
        displacement,
    } = at_nodes;
    for (what, values, each) in [
        ("density", density, 1),
        ("stress", stress, 1),
        ("displacement", displacement, 3),
    ] {
        if values.is_some_and(|v| v.len() != each * points) {
            return bad(format!("the mesh needs a {what} for each of its nodes"));
        }
    }
    // The length of an array comes before it.
    const LENGTH: usize = 8;
    let mut offset = 0;
    let mut array = |attributes: &str, bytes: usize| {
        let tag = format!("<DataArray {attributes} format=\"appended\" offset=\"{offset}\"/>\n");
        offset += LENGTH + bytes;
        tag
    };
    const DENSITY: &str = "type=\"Float32\" Name=\"density\"";
    let of_nodes: String = [
        (density, DENSITY),
        (stress, "type=\"Float32\" Name=\"von Mises stress\""),
        (
            displacement,
            "type=\"Float32\" Name=\"displacement\" NumberOfComponents=\"3\"",
        ),
    ]
    .into_iter()
    .filter_map(|(values, name)| Some(array(name, size_of_val(values?))))
    .collect();
    // What a viewer shows first
    let first = match (density, stress) {
        (Some(_), _) => " Scalars=\"density\"",
        (None, Some(_)) => " Scalars=\"von Mises stress\"",
        (None, None) => "",
    };
    let mut shown = String::new();
    if !of_nodes.is_empty() {
        shown = format!("<PointData{first}>\n{of_nodes}</PointData>\n");
    }
    if density.is_some() {
        shown += &format!(
            "<CellData Scalars=\"density\">\n{}</CellData>\n",
            array(DENSITY, 4 * count)
        );
    }
    let head = format!(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n\
         <UnstructuredGrid>\n<Piece NumberOfPoints=\"{points}\" NumberOfCells=\"{count}\">\n{shown}<Points>\n{}</Points>\n<Cells>\n{}{}{}</Cells>\n\
         </Piece>\n</UnstructuredGrid>\n<AppendedData encoding=\"raw\">\n_",
        array("type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\"", 24 * points),
        array("type=\"Int32\" Name=\"connectivity\"", 4 * mesh.nodes.len()),
        array("type=\"Int32\" Name=\"offsets\"", 4 * count),
        array("type=\"UInt8\" Name=\"types\"", count),
    );

    const END: &[u8] = b"\n</AppendedData>\n</VTKFile>\n";
    let mut out = head.into_bytes();
    make_room(&mut out, offset + END.len())?;
    let begin = |out: &mut Vec<u8>, bytes: usize| append(out, &(bytes as u64).to_le_bytes());
    for values in [density, stress, displacement].into_iter().flatten() {
        begin(&mut out, size_of_val(values))?;
        each(&mut out, values.iter(), cx, |out, x| out.write_all(&x.to_le_bytes()))?;
    }
    if let Some(density) = density {
        begin(&mut out, 4 * count)?;
        each(&mut out, cells(mesh)?, cx, |out, (_, nodes)| {
            let sum: f64 = nodes.iter().map(|n| f64::from(density[*n as usize])).sum();
            out.write_all(&((sum / nodes.len() as f64) as f32).to_le_bytes())
        })?;
    }
    begin(&mut out, 24 * points)?;
    each(&mut out, mesh.points.as_flattened().iter(), cx, |out, x| {
        out.write_all(&x.to_le_bytes())
    })?;
    begin(&mut out, 4 * mesh.nodes.len())?;
    each(&mut out, mesh.nodes.iter(), cx, |out, n| {
        out.write_all(&n.to_le_bytes())
    })?;
    begin(&mut out, 4 * count)?;
    let mut end = 0;
    each(&mut out, cells(mesh)?, cx, |out, (_, nodes)| {
        end += nodes.len() as u32;
        out.write_all(&end.to_le_bytes())
    })?;
    begin(&mut out, count)?;
    each(&mut out, mesh.kinds.iter(), cx, |out, kind| {
        out.push(match kind {
            CellKind::Tetrahedron => 10,
            CellKind::Hexahedron => 12,
            CellKind::Prism => 13,
            CellKind::Pyramid => 14,
        });
        Ok(())
    })?;
    append(&mut out, END)?;
    Ok(out)
}
