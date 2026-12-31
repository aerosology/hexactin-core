//! Damaged files: a clear error, never a panic.

mod support;

use support::*;

#[test]
fn a_damaged_stl_says_what_is_wrong() {
    let good = binary(&cuboid([0.0; 3], [1.0; 3], 2));
    let words = String::from_utf8(text(&cuboid([0.0; 3], [1.0; 3], 1))).unwrap();
    let with = |at: usize, bytes: &[u8]| {
        let mut bad = good.clone();
        bad[at..at + bytes.len()].copy_from_slice(bytes);
        bad
    };
    let cut = words.find("endloop").unwrap();
    for (what, bytes, reason) in [
        ("empty", Vec::new(), "empty"),
        ("only a head", [b"part ", &good[5..60]].concat(), "cut off"),
        (
            "cut off",
            good[..good.len() - 7].to_vec(),
            "names 48 triangles, but its length fits 47.9",
        ),
        ("a count too small", with(80, &47u32.to_le_bytes()), "names 47"),
        (
            "a count too large",
            with(80, &u32::MAX.to_le_bytes()),
            "names 4294967295",
        ),
        ("a count of 0", with(80, &[0; 4]), "names 0 triangles"),
        (
            "not a number",
            with(84 + 50 * 3 + 12, &f32::NAN.to_le_bytes()),
            "triangle 4 has",
        ),
        (
            "infinite",
            with(84 + 12, &f32::INFINITY.to_le_bytes()),
            "triangle 1 has",
        ),
        (
            "text without triangles",
            b"solid x\nendsolid x\n".to_vec(),
            "no triangles",
        ),
        (
            "text cut off",
            words.as_bytes()[..cut].to_vec(),
            "line 7: the file ends where \"endloop\"",
        ),
        (
            "text without its end",
            words.replace("endsolid a part", "").into_bytes(),
            "\"facet\" should follow",
        ),
        (
            "text with a wrong number",
            words.replacen("vertex ", "vertex 1,5", 1).into_bytes(),
            "line 4: \"1,5",
        ),
        (
            "text with no number",
            words.replacen("vertex 0e0", "vertex nan", 1).into_bytes(),
            "line 4: a coordinate",
        ),
        ("one point", binary(&[[[2.0; 3]; 3]]), "one place"),
        (
            "needles only",
            binary(&[[[0.0; 3], [0.0; 3], [1.0; 3]]]),
            "no triangle of the file has an area",
        ),
    ] {
        let found = refusal("part.stl", &bytes);
        assert!(found.contains(reason), "{what}: {found}");
    }
}

#[test]
fn an_index_out_of_range_is_refused() {
    let vtk = String::from_utf8(file("mixed-4-text.vtk")).unwrap();
    for node in ["99", "-1", "4000000000", "1.5"] {
        let bad = vtk.replacen("8 0 1 2 3", &format!("8 0 1 2 {node}"), 1);
        assert_ne!(bad, vtk);
        assert!(refusal("", bad.as_bytes()).contains("node"), "{node}");
    }
}

/// Only a panic or an endless loop fails this test.
fn survives(name: &str, bytes: &[u8]) -> bool {
    match open(name, bytes) {
        Ok(part) => {
            let count = part.surface.triangles.len();
            let faces = part.faces(30.0).unwrap();
            assert_eq!(faces.of_triangle.len(), count);
            assert!(part.report.area.is_finite() && part.report.volume.is_none_or(f64::is_finite));
            let points = part.surface.points.len();
            assert!(part.surface.triangles.iter().flatten().all(|p| (*p as usize) < points));
            true
        }
        Err(_) => false,
    }
}

#[test]
fn random_bytes_never_panic() {
    let mut random = Random(1);
    let heads: [&[u8]; 8] = [
        b"",
        b"solid ",
        b"$MeshFormat\n4.1 1 8\n\x01\0\0\0\n$EndMeshFormat\n$Nodes\n",
        b"$MeshFormat\n2.2 1 8\n\x01\0\0\0\n$EndMeshFormat\n$Elements\n",
        b"# vtk DataFile Version 5.1\n\nBINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS 9 float\n",
        b"<VTKFile type=\"UnstructuredGrid\"><Piece NumberOfPoints=\"3\" NumberOfCells=\"1\"><Points><DataArray type=\"Float32\">",
        b"*NODE\n",
        b"GRID,",
    ];
    for round in 0..50_000 {
        let mut bytes = heads[round % heads.len()].to_vec();
        for _ in 0..random.below(400) {
            // Half of the files are made of letters that mean something.
            let letters = b"0123456789 .,-+e\n\n*$<>=\"SCGD";
            bytes.push(if round % 16 < 8 {
                random.below(256) as u8
            } else {
                letters[random.below(letters.len())]
            });
        }
        survives("part", &bytes);
        let count = 1 + random.below(6);
        let mut stl: Vec<u8> = (0..84 + 50 * count).map(|_| random.below(256) as u8).collect();
        stl[80..84].copy_from_slice(&(count as u32).to_le_bytes());
        survives("part.stl", &stl);
    }
}

#[test]
fn mutated_files_never_panic() {
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/files"))
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e != "py"))
        .map(|p| {
            (
                p.file_name().unwrap().to_str().unwrap().to_string(),
                std::fs::read(p).unwrap(),
            )
        })
        .collect();
    assert!(files.len() > 25);
    files.push(("part.stl".into(), binary(&cuboid([0.0; 3], [1.0; 3], 2))));
    files.push(("part.stl".into(), text(&cuboid([0.0; 3], [1.0; 3], 2))));
    // The order of a directory is not the same everywhere.
    files.sort();
    let mut random = Random(2);
    let (mut read, mut rounds) = (0, 0);
    for (name, good) in &files {
        let before = read;
        for round in 0..5000 {
            let mut bytes = good.clone();
            for _ in 0..1 + random.below(3) {
                let at = random.below(bytes.len());
                match (round + random.below(2)) % 7 {
                    0 => bytes[at] = random.below(256) as u8,
                    1 => bytes[at] ^= 1 << random.below(8),
                    2 => bytes.truncate(at + 1),
                    3 => bytes[at] = b"0123456789-. \n"[random.below(14)],
                    4 => {
                        let end = bytes.len().min(at + 1 + random.below(40));
                        bytes.drain(at..end);
                    }
                    5 => {
                        let end = bytes.len().min(at + 1 + random.below(40));
                        let copy = bytes[at..end].to_vec();
                        bytes.splice(at..at, copy);
                    }
                    _ => {
                        let extreme: [&[u8]; 5] = [&[255; 8], &[0; 8], b"4294967295", b"1e308", &[0, 0, 0, 128]];
                        let new = extreme[random.below(5)];
                        let end = bytes.len().min(at + new.len());
                        bytes.splice(at..end, new.iter().copied());
                    }
                }
                if bytes.is_empty() {
                    break;
                }
            }
            read += usize::from(survives(name, &bytes));
            rounds += 1;
        }
        // Otherwise the file never got as far as its reader.
        assert!(
            read > before || name.contains("lz4") || name.contains("quadratic"),
            "{name}"
        );
    }
    // Both outcomes occur, so the mutations are neither harmless nor all caught at once.
    assert!(read > rounds / 20 && read < rounds * 19 / 20, "{read} of {rounds}");
}

#[test]
fn packed_zeros_do_not_fill_the_memory() {
    let zeros = miniz_oxide::deflate::compress_to_vec_zlib(&vec![0; 1 << 24], 6);
    let mut data = Vec::new();
    for n in [1, 1 << 24, 0, zeros.len() as u32] {
        data.extend(n.to_le_bytes());
    }
    data.extend(&zeros);
    let mut bytes = br#"<VTKFile type="UnstructuredGrid" compressor="vtkZLibDataCompressor"><UnstructuredGrid>
        <Piece NumberOfPoints="4" NumberOfCells="1"><Points>
        <DataArray type="Float32" NumberOfComponents="3" format="appended" offset="0"/></Points></Piece>
        </UnstructuredGrid><AppendedData encoding="raw">_"#
        .to_vec();
    bytes.extend(&data);
    bytes.extend(b"</AppendedData></VTKFile>");
    assert!(refusal("", &bytes).contains("longer than"));
}

#[test]
fn a_file_of_several_pieces_is_not_read_in_half() {
    let text = String::from_utf8(file("mixed-text.vtu")).unwrap();
    let (from, to) = (text.find("<Piece").unwrap(), text.find("</Piece>").unwrap() + 8);
    let two = [&text[..to], &text[from..]].concat();
    // The same cells twice, each piece with points of its own.
    let part = open("", two.as_bytes()).unwrap();
    assert_eq!((part.report.bodies, part.volume.unwrap().mesh.kinds.len()), (2, 10));
    for cut in [to, to + 30, to + 300, to + 900, two.find("</VTKFile").unwrap()] {
        refusal("", &two.as_bytes()[..cut]);
    }
    // One damaged tag must not hide a piece either.
    for tag in ["<Piece", "</Piece"] {
        for (at, _) in two.match_indices(tag) {
            let mut bytes = two.clone().into_bytes();
            bytes[at + tag.len() - 1] = b'x';
            refusal("", &bytes);
        }
    }
}

/// A step reads a piece of an STL file; all else is done in steps that take the longer the larger the part is.
#[test]
fn a_cancel_is_heard_during_every_long_step() {
    use std::time::{Duration, Instant};
    use topo_core::job::{CancelWord, Context, Job, JobError, Status};
    let pool = topo_core::pool::Pool::new();
    let mut mesh = String::from("*Node\n");
    let n = 60;
    let number = |x: usize, y: usize, z: usize| 1 + x + (n + 1) * (y + (n + 1) * z);
    for i in 0..(n + 1usize).pow(3) {
        mesh += &format!(
            "{}, {}, {}, {}\n",
            i + 1,
            i % (n + 1),
            i / (n + 1) % (n + 1),
            i / (n + 1) / (n + 1)
        );
    }
    mesh += "*Element, type=C3D8, elset=All\n";
    for i in 0..n.pow(3) {
        let (x, y, z) = (i % n, i / n % n, i / n / n);
        let below = [
            number(x, y, z),
            number(x + 1, y, z),
            number(x + 1, y + 1, z),
            number(x, y + 1, z),
        ];
        mesh += &format!("{}", i + 1);
        for node in below.into_iter().chain(below.map(|b| b + (n + 1) * (n + 1))) {
            mesh += &format!(",{node}");
        }
        mesh += "\n";
    }
    for (name, bytes) in [
        ("stl", binary(&cuboid([0.0; 3], [1.0; 3], 200))),
        ("inp", mesh.into_bytes()),
    ] {
        // Step `last` alone, cancelled after `wait` or not at all.
        let run = |last: usize, wait: Option<Duration>| {
            let cancel = CancelWord::new();
            let cx = Context {
                pool: &pool,
                cancel: &cancel,
                id: 1,
            };
            let mut job = topo_geom::OpenFile::new("", bytes.clone()).unwrap();
            if (0..last).any(|_| job.step(&cx).unwrap() == Status::Done) {
                return None;
            }
            std::thread::scope(|scope| {
                let start = Instant::now();
                if let Some(wait) = wait {
                    let cancel = &cancel;
                    scope.spawn(move || {
                        std::thread::sleep(wait);
                        cancel.request(1);
                    });
                }
                Some((job.step(&cx), start.elapsed()))
            })
        };
        let times: Vec<Duration> = (0..).map_while(|last| run(last, None)).map(|(_, time)| time).collect();
        let long = times.iter().sum::<Duration>() / 8;
        assert!(times.iter().any(|time| *time > long), "{name}: {times:?}");
        for (last, time) in times.iter().enumerate().filter(|(_, time)| **time > long) {
            // On a busy computer the cancel may come too late once.
            let heard = (0..5).any(|_| run(last, Some(*time / 4)).unwrap().0 == Err(JobError::Cancelled));
            assert!(heard, "{name}: step {last} of {times:?}");
        }
    }
}
