#!/usr/bin/env node
// Builds core/topo-wasm for the browser into module/src/wasm/ (generated, not in git):
//   threaded/  shared memory and atomics; needs a cross-origin isolated page
//   single/    one thread, for pages without that isolation
//   crates.json  the license texts of the Rust code in both (for module/config/delivery.ts)
// Usage: node core/build.mjs [threaded|single]   (default: both)
import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const CORE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.dirname(CORE);
const OUT = path.join(ROOT, 'module', 'src', 'wasm');
const TARGET = 'wasm32-unknown-unknown';
const CARGO_HOME = process.env.CARGO_HOME ?? path.join(homedir(), '.cargo');
const env = { ...process.env, PATH: `${path.join(CARGO_HOME, 'bin')}${path.delimiter}${process.env.PATH ?? ''}` };

// The generated glue creates the memory, which the pool threads import as well: up to the 4 GiB that wasm32 can address.
const LINK = ['--import-memory', '--max-memory=4294967296'];
const VARIANTS = {
  threaded: {
    features: '+simd128,+bulk-memory,+mutable-globals,+atomics',
    // wasm-bindgen needs the thread-local-storage symbols to set up each thread.
    link: [...LINK, '--shared-memory', ...['__wasm_init_tls', '__tls_size', '__tls_align', '__tls_base'].map((s) => `--export=${s}`)],
    cargo: ['-Z', 'build-std=std,panic_abort'], // the shipped standard library is built without atomics
  },
  single: { features: '+simd128,+bulk-memory,+mutable-globals', link: LINK, cargo: [] },
};

const fail = (message) => {
  console.error(message);
  process.exit(1);
};
const read = (cmd, args) => spawnSync(cmd, args, { cwd: CORE, env, encoding: 'utf8', maxBuffer: 1 << 28 }).stdout?.trim() ?? '';
const run = (cmd, args, extra = {}) =>
  new Promise((resolve) => {
    const child = spawn(cmd, args, { cwd: CORE, env: { ...env, ...extra }, stdio: 'inherit' });
    child.on('error', (e) => fail(`cannot run ${cmd}: ${e.message}`));
    child.on('exit', (code) => (code === 0 ? resolve() : process.exit(code ?? 1)));
  });

const wanted = process.argv.slice(2);
if (wanted.some((v) => !(v in VARIANTS))) fail('usage: node core/build.mjs [threaded|single]');

const crate = /^name = "wasm-bindgen"\r?\nversion = "([^"]*)"/m.exec(readFileSync(path.join(CORE, 'Cargo.lock'), 'utf8'))?.[1];
const cli = read('wasm-bindgen', ['--version']).split(' ')[1];
if (cli !== crate) fail(`wasm-bindgen ${cli ?? '(not installed)'} found, ${crate} needed:\n  cargo install wasm-bindgen-cli --version ${crate} --locked`);

// The wasm depends on the sources only and names no path of this computer.
const remap = [[ROOT, '/hexactine-core'], [path.join(CARGO_HOME, 'registry'), '/cargo'], [read('rustc', ['--print', 'sysroot']), '/rust']]
  .filter(([from]) => from)
  .map(([from, to]) => `--remap-path-prefix=${from}=${to}`);
const hash = read('git', ['rev-parse', '--short', 'HEAD']) || 'dev';

async function build(name) {
  const v = VARIANTS[name];
  const flags = [`-Ctarget-feature=${v.features}`, ...v.link.map((a) => `-Clink-arg=${a}`), ...remap];
  const target = path.join(CORE, 'target', `wasm-${name}`);
  const out = path.join(OUT, name);
  await run('cargo', ['build', '-p', 'topo-wasm', '--release', '--locked', '--quiet', '--target', TARGET, '--target-dir', target, ...v.cargo], {
    CARGO_ENCODED_RUSTFLAGS: flags.join('\x1f'),
    TOPO_GIT_HASH: hash,
  });
  rmSync(out, { recursive: true, force: true });
  await run('wasm-bindgen', ['--target', 'web', '--out-dir', out, path.join(target, TARGET, 'release', 'topo_wasm.wasm')]);
  const wasm = path.join(out, 'topo_wasm_bg.wasm');
  const text = readFileSync(wasm).toString('latin1');
  if (['/home/', '/Users/', 'C:\\Users\\'].some((p) => text.includes(p))) fail(`${wasm} contains a path of this computer`);
  console.log(`topo-wasm ${name}: ${(statSync(wasm).size / 1024).toFixed(0)} KiB in ${path.relative(ROOT, out)}`);
}

/** The crates behind topo-wasm, which `cargo metadata` lists for the browser, and the standard library. */
function writeLicenses() {
  const { packages, resolve } = JSON.parse(read('cargo', ['metadata', '--format-version', '1', '--locked', '--filter-platform', TARGET]));
  const byId = new Map(packages.map((p) => [p.id, p]));
  const needs = new Map(resolve.nodes.map((n) => [n.id, n.deps.filter((d) => d.dep_kinds.some((k) => k.kind === null)).map((d) => d.pkg)]));
  const found = new Set([packages.find((p) => p.name === 'topo-wasm').id]);
  for (const id of found) needs.get(id).forEach((next) => found.add(next));
  const crates = [...found].map((id) => byId.get(id)).filter((p) => p.source !== null).map((p) => {
    const dir = path.dirname(p.manifest_path);
    const texts = readdirSync(dir).filter((f) => /^(licen[sc]e|copying|notice)/i.test(f)).sort().map((f) => readFileSync(path.join(dir, f), 'utf8'));
    if (texts.length === 0) fail(`${p.name} ${p.version} comes without a license text`);
    return { name: p.name, version: p.version, license: p.license, texts };
  });
  const licenses = path.join(read('rustc', ['--print', 'sysroot']), 'share', 'doc', 'rust', 'licenses');
  const texts = ['MIT.txt', 'Apache-2.0.txt'].map((f) => readFileSync(path.join(licenses, f), 'utf8'));
  crates.push({ name: 'Rust standard library', version: read('rustc', ['--version']).split(' ')[1], license: 'MIT OR Apache-2.0', texts });
  crates.sort((a, b) => (a.name < b.name ? -1 : 1));
  mkdirSync(OUT, { recursive: true });
  writeFileSync(path.join(OUT, 'crates.json'), JSON.stringify(crates));
}

writeLicenses();
await Promise.all((wanted.length ? wanted : Object.keys(VARIANTS)).map(build));
