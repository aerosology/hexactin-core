import { readdirSync, readFileSync } from 'node:fs';
import { expect, it } from 'vitest';

const root = new URL('../../', import.meta.url);
const read = (path: string) => readFileSync(new URL(path, root), 'utf8');

/** The lines of docs/structure.md about files, by their path. */
const lines = new Map(
  read('docs/structure.md').split(/^## /m).flatMap((section) => {
    const folder = /^`(.+)`\n/.exec(section)?.[1];
    return folder ? [...section.matchAll(/^\| `(.+?)` \| (.+) \|$/gm)].map(([, file = '', task = '']) => [`${folder}/${file}`, task] as const) : [];
  }),
);
const files = ['interface', 'module/src', 'module/config', 'core/topo-core/src', 'core/topo-geom/src', 'core/topo-wasm/src', 'core/topo-cli/src'].flatMap((folder) =>
  readdirSync(new URL(folder, root), { recursive: true, encoding: 'utf8' })
    .map((name) => name.replaceAll('\\', '/'))
    .filter((name) => /\.(ts|rs)$/.test(name) && !name.startsWith('wasm/')) // built
    .map((name) => `${folder}/${name}`),
);

it('docs/structure.md has a line for every source file and for no other', () => {
  expect([...lines.keys()].sort()).toEqual(files.sort());
});

it('the names in the line of a file are in it', () => {
  const gone = [...lines].flatMap(([path, task]) => {
    const code = files.includes(path) ? read(path) : '';
    return [...task.matchAll(/`([\w-]+)`/g)].filter(([, name = '']) => !new RegExp(`\\b${name}\\b`).test(code)).map(([, name = '']) => `${path}: ${name}`);
  });
  expect(gone).toEqual([]);
});

it('the files named where to start exist', () => {
  const start = /^## Where do I start\n([^]*?)^## /m.exec(read('docs/structure.md'))?.[1] ?? '';
  const named = [...start.matchAll(/`([\w/-]+\.(?:ts|rs))`/g)].map(([, path = '']) => path);
  expect(named.length).toBeGreaterThan(20);
  expect(named.filter((path) => !files.includes(path))).toEqual([]);
});
