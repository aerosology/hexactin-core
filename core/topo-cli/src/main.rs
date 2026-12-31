//! `hexactine faces <file> [--angle A]`: the faces of a part with their numbers. `hexactine optimize <job.json> <result.stl>
//! [--threads N]`: computes a job on them. `docs/command-line.md` describes both.
//!
//! `hexactine mesh <file> <size> <result.msh|result.vtu> [--angle A] [--layer]`: hexahedra that follow the faces of a part.
//!
//! `hexactine check [--cells N] [--threads N]`: the system check natively, printed as JSON.
//!
//! `hexactine run <case.json> [--free] [--threads N] [--iterations N] [--half AXES]`: computes a case of `fixtures/reference/` and prints how
//! far it is from the reference. With `--free` cubes are computed as a free mesh; tetrahedra always are. The arrays of
//! `shell_3d` come from `shell_3d.py`. `--half x` or `--half xz` computes the half or quarter of a grid that is symmetric about
//! the planes normal to these axes.

mod case;
mod part;

use case::Case;
use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;
use topo_core::check::{Params, SystemCheck, checksum};
use topo_core::job::{CancelWord, Context, Job, Status};
use topo_core::pool::NativePool;
use topo_core::symmetry::{Symmetry, Turn};

const USAGE: &str = "usage: hexactine faces <file> [--angle A]
       hexactine optimize <job.json> <result.stl> [--threads N]
       hexactine mesh <file> <size> <result.msh|result.vtu> [--angle A] [--layer]
       hexactine check [--cells N] [--threads N]
       hexactine run <case.json> [--free] [--threads N] [--iterations N] [--half AXES]";

fn check(options: &[String]) -> Result<(), Box<dyn Error>> {
    let mut cells = 128;
    let mut threads = std::thread::available_parallelism()?.get();
    for pair in options.chunks(2) {
        match pair {
            [name, value] if name == "--cells" => cells = value.parse()?,
            [name, value] if name == "--threads" => threads = value.parse()?,
            _ => return Err(USAGE.into()),
        }
    }
    let pool = NativePool::new(threads)?;
    let cancel = CancelWord::new();
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let mut job = SystemCheck::new(Params::new(cells))?;
    let start = Instant::now();
    while job.step(&cx)? == Status::Running {}
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let out = job.outcome();
    println!(
        "{{\n  \"cells\": {cells},\n  \"iterations\": {},\n  \"center\": {},\n  \"checksum\": \"{:016x}\",\n  \"threads\": {},\n  \"ms\": {ms:.1}\n}}",
        out.iterations,
        out.center,
        out.checksum,
        pool.threads(),
    );
    Ok(())
}

fn run(path: &str, options: &[String]) -> Result<(), Box<dyn Error>> {
    let (free, options) = match options.split_first() {
        Some((first, rest)) if first == "--free" => (true, rest),
        _ => (false, options),
    };
    let mut case = Case::read(Path::new(path), free)?;
    let mut threads = std::thread::available_parallelism()?.get();
    for pair in options.chunks(2) {
        match pair {
            [name, value] if name == "--threads" => threads = value.parse()?,
            [name, value] if name == "--iterations" => {
                case.parameters.max_iterations = value.parse::<usize>()?.min(case.history.len());
            }
            [name, axes] if name == "--half" && !free => {
                let halved = ['x', 'y', 'z'].map(|axis| axes.contains(axis));
                let chosen: Vec<Turn> = (0..3).filter(|d| halved[*d]).map(Turn::mirror).collect();
                case.symmetry = Symmetry::new(&chosen, halved);
            }
            _ => return Err(USAGE.into()),
        }
    }
    let pool = NativePool::new(threads)?;
    let cancel = CancelWord::new();
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let (start, mut before) = (Instant::now(), Instant::now());
    let mut times = vec![];
    println!("iteration     beta         compliance     volume   change  solver       ms");
    let (job, most) = case.run(&cx, |i| {
        let ms = before.elapsed().as_secs_f64() * 1e3;
        before = Instant::now();
        times.push(ms);
        println!(
            "{:9} {:8} {:18.10} {:10.6} {:8.5} {:7} {ms:8.1}",
            i.number, i.beta, i.compliance, i.volume, i.change, i.solver_iterations
        );
    })?;
    times.sort_by(f64::total_cmp);
    println!(
        "\n{} threads, {:.1} s, median {:.1} ms per iteration",
        pool.threads(),
        start.elapsed().as_secs_f64(),
        times[times.len() / 2]
    );
    println!("checksum of the design {:016x}", checksum(&job.state().design));
    println!("largest deviation from the reference");
    println!(
        "  compliance  {:.1e} relative, {:.1e} from beta = 16 on",
        most.compliance, most.compliance_sharp
    );
    println!("  volume      {:.1e}", most.volume);
    println!("  change      {:.1e}", most.change);
    if case.parameters.max_iterations == case.history.len()
        && job.state().design.len() == case.problem.zones.len()
        && let Some([design, physical]) = case.compare_end(&job)
    {
        println!("  design      {design:.1e} at the end");
        println!("  physical    {physical:.1e} at the end");
    }
    Ok(())
}

fn faces(path: &str, options: &[String]) -> Result<(), Box<dyn Error>> {
    let angle = match options {
        [] => 30.0,
        [name, value] if name == "--angle" => value.parse()?,
        _ => return Err(USAGE.into()),
    };
    let pool = NativePool::new(std::thread::available_parallelism()?.get())?;
    let cancel = CancelWord::new();
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    print!("{}", part::faces(Path::new(path), angle, &cx)?);
    Ok(())
}

fn mesh(path: &str, size: &str, result: &str, options: &[String]) -> Result<(), Box<dyn Error>> {
    let (mut angle, mut layer, mut rest) = (30.0, false, options);
    while let [name, others @ ..] = rest {
        rest = match (name.as_str(), others) {
            ("--layer", _) => {
                layer = true;
                others
            }
            ("--angle", [value, others @ ..]) => {
                angle = value.parse()?;
                others
            }
            _ => return Err(USAGE.into()),
        };
    }
    let as_vtu = part::is_vtu(result)?;
    let pool = NativePool::new(std::thread::available_parallelism()?.get())?;
    let cancel = CancelWord::new();
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let start = Instant::now();
    let fitted = part::mesh(Path::new(path), size.parse()?, angle, layer, &cx)?;
    let took = start.elapsed().as_secs_f64();
    std::fs::write(result, part::mesh_file(as_vtu, &fitted, &cx)?).map_err(|e| format!("{result}: {e}"))?;
    println!(
        "{} hexahedra in {:.2} s, {:.2} % of the volume, worst corner {:.2} of a right one, {:.1} % of the surface left out",
        fitted.part.volume.map_or(0, |v| v.mesh.kinds.len()),
        took,
        100.0 * fitted.volume,
        fitted.worst,
        100.0 * fitted.left_out,
    );
    Ok(())
}

fn optimize(job: &str, result: &str, options: &[String]) -> Result<(), Box<dyn Error>> {
    let threads = match options {
        [] => std::thread::available_parallelism()?.get(),
        [name, value] if name == "--threads" => value.parse()?,
        _ => return Err(USAGE.into()),
    };
    let pool = NativePool::new(threads)?;
    let cancel = CancelWord::new();
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    println!("iteration     beta         compliance     volume   change");
    let out = part::optimize(Path::new(job), &cx, |i| {
        let limited = match (i.displacement, i.stress) {
            (Some(u), _) => format!("  moves {u:.6}"),
            (_, Some(stress)) => format!("  stress {stress:.6}"),
            _ => String::new(),
        };
        println!(
            "{:9} {:8} {:18.10} {:10.6} {:8.5}{limited}",
            i.number, i.beta, i.compliance, i.volume, i.change
        );
    })?;
    std::fs::write(result, part::stl(&out.surface)).map_err(|e| format!("{result}: {e}"))?;
    println!(
        "{}, checksum of the design {:016x}",
        if out.run.converged() {
            "converged"
        } else {
            "stopped at the last iteration"
        },
        out.checksum()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.split_first() {
        Some((command, options)) if command == "check" => check(options),
        Some((command, [path, options @ ..])) if command == "faces" => faces(path, options),
        Some((command, [path, size, result, options @ ..])) if command == "mesh" => mesh(path, size, result, options),
        Some((command, [job, result, options @ ..])) if command == "optimize" => optimize(job, result, options),
        Some((command, [path, options @ ..])) if command == "run" => run(path, options),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
