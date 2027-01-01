// What the finished module needs beside its own files: the license texts of everything in it, and compressed files.
import { readdirSync, readFileSync } from 'node:fs';
import { copyFile, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { brotliCompress, constants, gzip } from 'node:zlib';
import type { Plugin } from 'vite';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));

interface Component {
  readonly name: string;
  readonly version: string;
  readonly license: string;
  readonly texts: readonly string[];
}

/** The npm package a file belongs to. */
function packageOf(file: string): Component | null {
  const [, dir] = /^\0?(.*\/node_modules\/(?:@[^/]+\/)?[^/]+)\//.exec(file) ?? [];
  if (dir === undefined) return null;
  const { name, version, license } = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')) as Component;
  const names = readdirSync(dir).filter((n) => /licen[sc]e|copying|notice|^source\.txt$/i.test(n));
  if (names.length === 0) throw new Error(`${name} comes without a license text`);
  return { name, version, license, texts: names.sort().map((n) => readFileSync(join(dir, n), 'utf8')) };
}

export function licenses(files: Iterable<string>): string {
  const packages = new Map<string, Component>();
  for (const file of files) {
    const found = packageOf(file);
    if (found) packages.set(`${found.name} ${found.version}`, found);
  }
  const crates = JSON.parse(readFileSync(join(ROOT, 'module/src/wasm/crates.json'), 'utf8')) as Component[];
  // One text once, with everything it belongs to.
  const owners = new Map<string, string[]>();
  for (const { name, version, license, texts } of [...[...packages.values()].sort((a, b) => (a.name < b.name ? -1 : 1)), ...crates]) {
    for (const text of texts) {
      const key = text.replaceAll('\r\n', '\n').trim();
      owners.set(key, [...(owners.get(key) ?? []), `${name} ${version} (${license})`]);
    }
  }
  const { version } = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8')) as Component;
  const line = '='.repeat(80);
  return [
    `Hexactine Core ${version}, source code: https://github.com/aerosology/hexactine-core/tree/v${version}`,
    readFileSync(join(ROOT, 'NOTICE.md'), 'utf8').trim(),
    'The texts of all licenses follow, first that of Hexactine Core itself.',
    `${line}\nHexactine Core (GPL-3.0-or-later)\n${line}`,
    readFileSync(join(ROOT, 'LICENSE'), 'utf8').trim(),
    ...[...owners].flatMap(([text, names]) => [`${line}\n${names.join('\n')}\n${line}`, text]),
    '',
  ].join('\n\n');
}

/** The highest, 11, takes a minute instead of 5 s and makes the STEP reader 12 % smaller. */
const BROTLI = 9;

async function compress(dir: string) {
  const [brotli, zip] = [promisify(brotliCompress), promisify(gzip)];
  const names = readdirSync(dir, { recursive: true, encoding: 'utf8' }).filter((n) => /\.(js|wasm|txt)$/.test(n));
  await Promise.all(
    names.map(async (name) => {
      const file = join(dir, name);
      const content = await readFile(file);
      await Promise.all([
        brotli(content, { params: { [constants.BROTLI_PARAM_QUALITY]: BROTLI } }).then((c) => writeFile(`${file}.br`, c)),
        zip(content, { level: 9 }).then((c) => writeFile(`${file}.gz`, c)),
      ]);
    }),
  );
}

export function delivery(): { module: Plugin; worker: Plugin } {
  const files = new Set<string>();
  /** The nested workers are bundles of their own, finished before `worker.js`. */
  const collect: Pick<Plugin, 'apply' | 'generateBundle'> = {
    apply: 'build',
    generateBundle(_, bundle) {
      for (const output of Object.values(bundle)) {
        for (const file of output.type === 'chunk' ? output.moduleIds : output.originalFileNames) files.add(file);
        // With a query in its address the page would have another worker.js than this file, and both would run.
        if (output.type === 'chunk' && [...output.imports, ...output.dynamicImports].includes('worker.js')) this.error(`${output.fileName} imports worker.js`);
      }
    },
  };
  let dir = '';
  return {
    worker: { name: 'delivery-worker', ...collect },
    module: {
      name: 'delivery',
      ...collect,
      configResolved(config) {
        dir = join(config.root, config.build.outDir);
      },
      async closeBundle() {
        await writeFile(join(dir, 'LICENSES.txt'), licenses(files));
        await copyFile(join(ROOT, 'LICENSE'), join(dir, 'LICENSE'));
        await compress(dir);
      },
    },
  };
}
