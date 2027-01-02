//! `hexactine faces <file> [--angle A]`: the faces of a part with their numbers. `hexactine optimize <job.json> <result.stl>
//! [--evaluate <values.vtu>] [--recalculate <values.vtu>] [--struts <struts.stl>] [--threads N]`: computes a job on them, and on request
//! stress and displacement of the result, and a part made of struts in its place. `docs/command-line.md` describes both.
//!
//! `hexactine mesh <file> <size> <result.msh|result.vtu> [--angle A] [--layer]`: hexahedra that follow the faces of a part.
//!
//! `hexactine check [--cells N] [--threads N]`: the system check natively, printed as JSON.
//!
//! `hexactine run <case.json> [--free] [--threads N] [--iterations N] [--half AXES]`: computes a case of `fixtures/reference/` and prints how
//! far it is from the reference. With `--free` cubes are computed as a free mesh; tetrahedra always are. The arrays of
//! `shell_3d` come from `shell_3d.py`. `--half x` or `--half xz` computes the half or quarter of a grid that is symmetric about
//! the planes normal to these axes.

mod adjust;
mod case;
mod cut;
mod evaluate;
mod job_file;
mod part;
mod pockets;
mod struts;
mod threads;
mod tidy;

use case::Case;
use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;
use threads::Look;
use topo_core::check::{Params, SystemCheck, checksum};
use topo_core::job::{CancelWord, Context, Job, Status};
use topo_core::pool::NativePool;
use topo_core::symmetry::{Symmetry, Turn};

const USAGE: &str = "usage: hexactine faces <file> [--angle A]
       hexactine optimize <job.json> <result.stl> [--evaluate <values.vtu>] [--recalculate <values.vtu>] [--struts <struts.stl>]
                                                  [--adjust <adjusted.stl>] [--threads N]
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
    let most = std::thread::available_parallelism()?.get();
    let (mut threads, mut evaluated, mut recalculated) = (None, None, None);
    let (mut rebuilt, mut adjusted) = (None, None);
    for pair in options.chunks(2) {
        match pair {
            [name, value] if name == "--threads" => threads = Some(value.parse()?),
            [name, value] if name == "--evaluate" => evaluated = Some(value),
            [name, value] if name == "--recalculate" => recalculated = Some(value),
            [name, value] if name == "--struts" => rebuilt = Some(value),
            [name, value] if name == "--adjust" => adjusted = Some(value),
            _ => return Err(USAGE.into()),
        }
    }
    let cases = job_file::cases(Path::new(job))?;
    let [evaluated, recalculated] =
        [evaluated, recalculated].map(|name| name.map_or(vec![], |name| names(name, cases)));
    // Before the run, which may take hours
    writable(result, evaluated.iter().chain(&recalculated), [rebuilt, adjusted])?;
    let pool = NativePool::new(threads.unwrap_or(most))?;
    let cancel = CancelWord::new();
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    println!("iteration     beta         compliance     volume   change");
    let look = threads.is_none().then(|| Look::new(most));
    let then = part::Then {
        struts: rebuilt.is_some(),
        adjust: adjusted.is_some(),
    };
    let mut out = part::optimize(Path::new(job), then, &cx, look, |i| {
        let value = |name: &str, value: Option<f64>| value.map_or(String::new(), |x| format!("  {name} {x:.6}"));
        let limited = value("moves", i.displacement)
            + &value("stress", i.stress)
            + &value("frequency", i.finished_frequency.or(i.frequency));
        println!(
            "{:9} {:8} {:18.10} {:10.6} {:8.5}{limited}",
            i.number, i.beta, i.compliance, i.volume, i.change
        );
    })?;
    if let Some(i) = out.kept {
        println!(
            "the result is iteration {}, the lightest that meets its limits",
            i.number
        );
    }
    let write = |name: &str, bytes: Vec<u8>| std::fs::write(name, bytes).map_err(|e| format!("{name}: {e}"));
    let solid = out.part.solid(&cx)?;
    // None of the files depends on another one.
    let mut failed: Vec<String> = write(result, part::stl(&solid)).err().into_iter().collect();
    println!(
        "{}, checksum of the design {:016x}",
        if out.run.converged() {
            "converged"
        } else {
            "stopped at the last iteration"
        },
        out.checksum()
    );
    match out.frequency {
        Some(Some(frequency)) => println!("slowest natural frequency of the finished part {frequency:.6}"),
        Some(None) => {
            println!(
                "a mass is no longer joined to a support, or the solver cannot tell: no natural frequency of the finished part"
            )
        }
        None => {}
    }
    // `load`: that of the values, if there are several
    let mut finish = |what: &str, load: Option<usize>, name: &str, values: part::Result<(Vec<u8>, String)>| {
        let what = match load {
            Some(load) => format!("{what} of load case {}", load + 1),
            None => what.to_string(),
        };
        let written = values.map_err(|e| e.to_string()).and_then(|(file, report)| {
            if let Some(load) = load {
                print!("\nLoad case {}", load + 1);
            }
            print!("\n{report}");
            write(name, file)
        });
        failed.extend(written.err().map(|e| format!("{what}: {e}; {name} was not written")));
    };
    let several = |load: usize| cases.map(|_| load);
    let of_file = |values: evaluate::Values| (values.file, values.report);
    for (load, name) in evaluated.iter().enumerate() {
        let values = evaluate::evaluate(&mut out, load, &cx);
        finish("evaluation", several(load), name, values.map(of_file));
    }
    let part::Outcome {
        part,
        run,
        struts,
        adjustment,
        ..
    } = out;
    drop(run); // what follows may need its memory
    if let (Some(name), Some(entry)) = (rebuilt, struts) {
        let made = struts::rebuild(&part, &entry, &cx);
        finish(
            "struts",
            None,
            name,
            made.map(|(surface, report)| (part::stl(&surface), report)),
        );
    }
    if let (Some(name), Some(adjustment)) = (adjusted, adjustment) {
        let made = adjust::adjust(&part, &adjustment, &solid, &cx);
        finish(
            "adjusted surface",
            None,
            name,
            made.map(|(surface, report)| (part::stl(&surface), report)),
        );
    }
    if !recalculated.is_empty() {
        let cut = evaluate::cut_out(part, solid, &cx).map_err(|e| e.to_string());
        for (load, name) in recalculated.iter().enumerate() {
            let values = cut.as_ref().map_err(|e| e.as_str().into());
            let values = values.and_then(|cut| evaluate::recalculate(cut, load, &cx));
            finish("recalculation", several(load), name, values.map(of_file));
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(failed.join("\n").into())
    }
}

/// Of the files with values: one for each load case, `values-1.vtu` for the first.
fn names(name: &str, cases: Option<usize>) -> Vec<String> {
    let Some(cases) = cases else {
        return vec![name.into()];
    };
    let end = name.rfind('.').unwrap_or(name.len());
    (1..=cases)
        .map(|n| format!("{}-{n}{}", &name[..end], &name[end..]))
        .collect()
}

/// Refuses files of an optimization that cannot be written or would replace each other.
fn writable<'a>(
    result: &'a str,
    values: impl Iterator<Item = &'a String>,
    others: [Option<&'a String>; 2],
) -> Result<(), String> {
    let place = |name: &str| {
        let folder = match Path::new(name).parent() {
            Some(folder) if folder != Path::new("") => folder,
            _ => Path::new("."),
        };
        let folder = folder
            .canonicalize()
            .map_err(|e| format!("{name}: its folder cannot be used: {e}"))?;
        let file = Path::new(name)
            .file_name()
            .ok_or(format!("{name}: not the name of a file"))?;
        Ok::<_, String>(folder.join(file))
    };
    let mut places = vec![place(result)?];
    let others = others.into_iter().flatten().map(|name| (name, false));
    for (name, is_values) in others.chain(values.map(|name| (name, true))) {
        if is_values && !name.to_ascii_lowercase().ends_with(".vtu") {
            return Err(format!("{name}: stress and displacement can be written as .vtu"));
        }
        let own = place(name)?;
        if places.contains(&own) {
            return Err(format!("{name}: each result needs a file of its own"));
        }
        places.push(own);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_load_case_has_a_file_of_its_own() {
        assert_eq!(names("a.b/v.vtu", None), ["a.b/v.vtu"]);
        assert_eq!(names("a.b/v.vtu", Some(1)), ["a.b/v-1.vtu"]);
        assert_eq!(names("v.VTU", Some(2)), ["v-1.VTU", "v-2.VTU"]);
    }

    #[test]
    fn files_that_cannot_be_written_are_refused_before_the_run() {
        let folder = std::env::temp_dir();
        let at = |name: &str| folder.join(name).to_str().unwrap().to_string();
        let check = |result: &str, values: &[String]| writable(result, values.iter(), [None; 2]);
        assert_eq!(check(&at("r.stl"), &[at("a.vtu"), at("b.VTU")]), Ok(()));
        assert_eq!(check("r.stl", &["a.vtu".into()]), Ok(()));
        let refused = |result: &str, values: &[String], why: &str| {
            let error = check(result, values).unwrap_err();
            assert!(error.contains(why), "{error}");
        };
        refused(&at("r.stl"), &[at("a.txt")], "as .vtu");
        refused(&at("r.stl"), &[at("a.vtu"), at("./a.vtu")], "a file of its own");
        refused(&at("a.vtu"), &[at("a.vtu")], "a file of its own");
        refused(&at("r.stl"), &[at("no such folder/a.vtu")], "folder");
        refused(&at("no such folder/r.stl"), &[], "folder");
        let rebuilt = writable(&at("r.stl"), [].iter(), [None, Some(&at("r.stl"))]);
        assert!(rebuilt.unwrap_err().contains("a file of its own"));
    }
}
