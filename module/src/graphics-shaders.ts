/** The programs of the graphics card. They compute what `grid/multigrid.rs` and `gradients.rs` of the core do, on the same arrays. */

const GAUSS = 0.5773502691896258;
const NEAR = (1 + GAUSS) / 2;
const FAR = (1 - GAUSS) / 2;

/** As written into a uniform buffer: eight numbers. */
const GRID = /* wgsl */ `
struct Grid { cells: vec3u, row: u32, len: u32, keep: f32, add: f32, unused: f32 }
fn node(g: Grid, at: vec3u) -> u32 { return 8u + at.x + g.row * (at.y + (g.cells.y + 1u) * at.z); }
`;

/** What becomes of K x at a node. */
type Use = 'smooth' | 'residual' | 'product';
const USES: Record<Use, { bindings: string; code: string }> = {
  smooth: {
    bindings: `
@group(0) @binding(4) var<storage, read> inverse: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(6) var<storage, read_write> d: array<f32>;
@group(0) @binding(7) var<storage, read_write> to: array<f32>;`,
    code: `
  let q = vec3f(b[n], b[n + g.len], b[n + 2u * g.len]) - f;
  let m0 = vec3f(inverse[n], inverse[n + g.len], inverse[n + 2u * g.len]);
  let m1 = vec3f(inverse[n + 3u * g.len], inverse[n + 4u * g.len], inverse[n + 5u * g.len]);
  let z = vec3f(dot(m0, q), dot(vec3f(m0.y, m1.xy), q), dot(vec3f(m0.z, m1.yz), q));
  let step = g.keep * vec3f(d[n], d[n + g.len], d[n + 2u * g.len]) + g.add * z;
  d[n] = step.x; d[n + g.len] = step.y; d[n + 2u * g.len] = step.z;
  to[n] = x[n] + step.x; to[n + g.len] = x[n + g.len] + step.y; to[n + 2u * g.len] = x[n + 2u * g.len] + step.z;`,
  },
  residual: {
    bindings: `
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(7) var<storage, read_write> to: array<f32>;`,
    code: 'to[n] = b[n] - f.x; to[n + g.len] = b[n + g.len] - f.y; to[n + 2u * g.len] = b[n + 2u * g.len] - f.z;',
  },
  product: {
    bindings: '@group(0) @binding(7) var<storage, read_write> to: array<f32>;',
    code: 'to[n] = f.x; to[n + g.len] = f.y; to[n + 2u * g.len] = f.z;',
  },
};

const AXES = ['x', 'y', 'z'] as const;
const bit = (n: number, d: number): number => (n >> d) & 1;
const range = (n: number): number[] => Array.from({ length: n }, (_, i) => i);
/** The place of Gauss point or corner `q` among the four that share a derivative along `axis`. */
const across = (q: number, axis: number): number => {
  const [low = 0, high = 0] = [0, 1, 2].filter((d) => d !== axis);
  return bit(q, low) + 2 * bit(q, high);
};
const lane = (n: number): string => 'xyzw'[n] ?? '';

/** `elasticity.rs`: f = K x of one cell. */
function elementCode(write: (corner: number, sums: readonly string[]) => string): string {
  const lines: string[] = [];
  for (const [axis, name] of AXES.entries()) {
    const low = range(8).filter((c) => bit(c, axis) === 0);
    for (const c of range(3)) {
      const side = (step: number) => `vec4f(${low.map((corner) => `u${String(corner + step)}${String(c)}`).join(', ')})`;
      lines.push(`let d${String(c)}${name} = face(${side(1 << axis)} - ${side(0)}) * e.slope.${name};`);
      lines.push(`var s${String(c)}${name} = vec4f(0);`);
    }
  }
  for (const q of range(8)) {
    const at = AXES.map((_, axis) => lane(across(q, axis)));
    const d = (c: number, axis: number) => `d${String(c)}${AXES[axis] ?? ''}.${at[axis] ?? ''}`;
    const s = (c: number, axis: number) => `s${String(c)}${AXES[axis] ?? ''}.${at[axis] ?? ''}`;
    const stiffness = `${q < 4 ? 'low' : 'high'}.${lane(q % 4)}`;
    lines.push('{', `let lambda = ${stiffness} * e.lambda; let mu = ${stiffness} * e.mu;`);
    lines.push(`let pressure = lambda * (${range(3).map((c) => d(c, c)).join(' + ')});`);
    for (const c of range(3)) lines.push(`${s(c, c)} += pressure + 2.0 * mu * ${d(c, c)};`);
    for (const [a, b] of [[0, 1], [0, 2], [1, 2]] as const) {
      lines.push(`{ let shear = mu * (${d(a, b)} + ${d(b, a)}); ${s(a, b)} += shear; ${s(b, a)} += shear; }`);
    }
    lines.push('}');
  }
  for (const c of range(3)) {
    for (const name of AXES) lines.push(`let t${String(c)}${name} = face(s${String(c)}${name}) * e.slope.${name};`);
  }
  for (const corner of range(8)) {
    const sum = (c: number) => AXES.map((name, axis) => `${bit(corner, axis) ? '+' : '-'} t${String(c)}${name}.${lane(across(corner, axis))}`).join(' ').replace(/^\+/, '');
    lines.push(write(corner, range(3).map(sum)));
  }
  return lines.join('\n  ');
}

/** Written out, since an array with a running index would lie in slow memory on some cards. */
const CORNERS = range(8).map((corner) => {
  const c = String(corner);
  const values = range(3).map((d) => `let u${c}${String(d)} = x[n${c} + ${String(d)}u * g.len];`).join(' ');
  return `let n${c} = node(g, at + vec3u(${[0, 1, 2].map((d) => String(bit(corner, d))).join(', ')})); ${values}`;
}).join('\n  ');

/** As `Weights` of `accelerator.rs`. */
export type Weights = 'none' | 'shares' | 'stiffness';

/**
 * K x on the finest grid, where it needs no matrix: each cell writes its forces to memory, `SPRINGS` adds those of the springs, then each node adds
 * up those of eight cells (`gather`).
 */
export const cells = (weights: Weights): string => /* wgsl */ `
${GRID}
struct Element { slope: vec3f, lambda: f32, mu: f32, empty: f32, solid: f32 }
@group(0) @binding(0) var<uniform> g: Grid;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<uniform> e: Element;
${weights === 'stiffness' ? '' : '@group(0) @binding(3) var<storage, read> density: array<f32>;'}
${weights === 'none' ? '' : '@group(0) @binding(4) var<storage, read> weights: array<f32>;'}
@group(0) @binding(7) var<storage, read_write> forces: array<f32>;

fn face(v: vec4f) -> vec4f {
  let y = ${String(NEAR)} * v + ${String(FAR)} * v.yxwz;
  return ${String(NEAR)} * y + ${String(FAR)} * y.zwxy;
}

fn compute(cell: u32, count: u32, at: vec3u) {
  ${CORNERS}
  ${weights === 'none' ? '' : /* wgsl */ `
  let row = (g.cells.x + 7u) / 8u * 8u;
  let w = 8u * row * (at.y + g.cells.y * at.z) + at.x;
  let lower = vec4f(weights[w], weights[w + row], weights[w + 2u * row], weights[w + 3u * row]);
  let upper = vec4f(weights[w + 4u * row], weights[w + 5u * row], weights[w + 6u * row], weights[w + 7u * row]);`}
  ${weights === 'stiffness' ? 'let low = lower; let high = upper;' : /* wgsl */ `
  let front = face(vec4f(density[n0], density[n1], density[n2], density[n3]));
  let back = face(vec4f(density[n4], density[n5], density[n6], density[n7]));
  var low = max(${String(NEAR)} * front + ${String(FAR)} * back, vec4f(0));
  var high = max(${String(FAR)} * front + ${String(NEAR)} * back, vec4f(0));
  low = ${weights === 'shares' ? 'lower * ' : ''}(e.empty + e.solid * low * low * low);
  high = ${weights === 'shares' ? 'upper * ' : ''}(e.empty + e.solid * high * high * high);`}
  ${elementCode((corner, sums) => sums.map((sum, c) => `forces[cell + ${String(3 * corner + c)}u * count] = ${sum};`).join(' '))}
}

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) at: vec3u) {
  if (all(at < g.cells)) { compute(at.x + g.cells.x * (at.y + g.cells.y * at.z), g.cells.x * g.cells.y * g.cells.z, at); }
}`;

/** Adds the forces of the springs of `System.springs` to those of their cells. */
export const SPRINGS = /* wgsl */ `
${GRID}
@group(0) @binding(0) var<uniform> g: Grid;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> sprung: array<u32>;
@group(0) @binding(4) var<storage, read> springs: array<f32>;
@group(0) @binding(7) var<storage, read_write> forces: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&sprung)) { return; }
  let cell = sprung[id.x];
  let count = g.cells.x * g.cells.y * g.cells.z;
  let at = vec3u(cell % g.cells.x, (cell / g.cells.x) % g.cells.y, cell / (g.cells.x * g.cells.y));
  for (var c = 0u; c < 3u; c++) {
    var u = array<f32, 8>();
    for (var j = 0u; j < 8u; j++) { u[j] = x[node(g, at + vec3u(j & 1u, (j >> 1u) & 1u, j >> 2u)) + c * g.len]; }
    for (var i = 0u; i < 8u; i++) {
      var sum = 0.0;
      for (var j = 0u; j < 8u; j++) { sum += springs[192u * id.x + 64u * c + 8u * i + j] * u[j]; }
      forces[cell + (3u * i + c) * count] += sum;
    }
  }
}`;

export const gather = (use: Use): string => /* wgsl */ `
${GRID}
@group(0) @binding(0) var<uniform> g: Grid;
${use === 'smooth' ? '@group(0) @binding(1) var<storage, read> x: array<f32>;' : ''}
@group(0) @binding(3) var<storage, read> forces: array<f32>;
@group(0) @binding(8) var<storage, read> held: array<u32>;
${USES[use].bindings}
@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) at: vec3u) {
  if (any(at > g.cells)) { return; }
  let count = g.cells.x * g.cells.y * g.cells.z;
  var f = vec3f(0);
  for (var c = 0u; c < 8u; c++) {
    let cell = at - vec3u(c & 1u, (c >> 1u) & 1u, c >> 2u);
    // Below 0 it becomes very large, which is outside as well.
    if (any(cell >= g.cells)) { continue; }
    let m = cell.x + g.cells.x * (cell.y + g.cells.y * cell.z) + 3u * c * count;
    f += vec3f(forces[m], forces[m + count], forces[m + 2u * count]);
  }
  let n = node(g, at);
  f = select(f, vec3f(0), (vec3u(held[n]) & vec3u(1, 2, 4)) != vec3u(0));
  ${USES[use].code}
}`;

const BESIDE = /* wgsl */ `
fn outside(g: Grid, at: vec3u, step: vec3u) -> bool { return any(at + step < vec3u(1)) || any(at + step > g.cells + vec3u(1)); }
fn first(g: Grid, at: vec3u, perNode: u32) -> u32 { return perNode * g.row * (at.y + (g.cells.y + 1u) * at.z) + at.x; }
`;

/** Of `HALVE`: 27 blocks with nine halves and one left over. */
export const HALVED = 27 * 5;

/**
 * The matrix of a coarser grid in half precision, two numbers per word. A power of two per node, which is in the half left over of its first block,
 * brings the largest entry of the node to 1: half precision has no room for the small numbers of empty cells beside the large ones of full cells.
 */
export const HALVE = /* wgsl */ `
${GRID}
${BESIDE}
@group(0) @binding(0) var<uniform> g: Grid;
@group(0) @binding(3) var<storage, read> matrix: array<f32>;
@group(0) @binding(7) var<storage, read_write> to: array<u32>;
@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) at: vec3u) {
  if (any(at > g.cells)) { return; }
  let start = first(g, at, 243u);
  var most = 0.0;
  for (var m = 0u; m < 27u; m++) {
    if (outside(g, at, vec3u(m % 3u, (m / 3u) % 3u, m / 9u))) { continue; }
    for (var c = 0u; c < 9u; c++) { most = max(most, abs(matrix[start + (9u * m + c) * g.row])); }
  }
  let power = frexp(most).exp;
  for (var m = 0u; m < 27u; m++) {
    var a = array<f32, 10>();
    for (var c = 0u; c < 9u; c++) { a[c] = ldexp(matrix[start + (9u * m + c) * g.row], -power); }
    if (m == 0u) { a[9] = f32(power); }
    for (var c = 0u; c < 5u; c++) { to[first(g, at, ${String(HALVED)}u) + (5u * m + c) * g.row] = pack2x16float(vec2f(a[2u * c], a[2u * c + 1u])); }
  }
}`;

/**
 * How the matrix of a coarser grid is read. Half precision is enough to smooth. The length of a step needs the core's own matrix: where
 * neighbors move nearly alike, their forces nearly cancel, and rounded numbers leave a wrong energy.
 */
const BLOCKS = {
  half: {
    perNode: HALVED, type: 'u32', scale: /* wgsl */ 'f = ldexp(f, vec3i(i32(unpack2x16float(matrix[start + 4u * g.row]).y)));',
    block: /* wgsl */ `
          let a0 = unpack2x16float(matrix[a]);
          let a1 = unpack2x16float(matrix[a + g.row]);
          let a2 = unpack2x16float(matrix[a + 2u * g.row]);
          let a3 = unpack2x16float(matrix[a + 3u * g.row]);
          let a4 = unpack2x16float(matrix[a + 4u * g.row]);
          f += vec3f(dot(vec3f(a0, a1.x), v), dot(vec3f(a1.y, a2), v), dot(vec3f(a3, a4.x), v));`,
  },
  single: {
    perNode: 243, type: 'f32', scale: '',
    block: /* wgsl */ `
          for (var c = 0u; c < 3u; c++) { f[c] += dot(vec3f(matrix[a + 3u * c * g.row], matrix[a + (3u * c + 1u) * g.row], matrix[a + (3u * c + 2u) * g.row]), v); }`,
  },
};

/** K x on a coarser grid. */
export const stencil = (use: Use, { perNode, type, scale, block } = BLOCKS[use === 'product' ? 'single' : 'half']): string => /* wgsl */ `
${GRID}
${BESIDE}
@group(0) @binding(0) var<uniform> g: Grid;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> matrix: array<${type}>;
${USES[use].bindings}

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) at: vec3u) {
  if (any(at > g.cells)) { return; }
  let n = node(g, at);
  let start = first(g, at, ${String(perNode)}u);
  var a = start;
  var f = vec3f(0);
  for (var k = 0u; k < 3u; k++) {
    for (var j = 0u; j < 3u; j++) {
      for (var i = 0u; i < 3u; i++) {
        if (!outside(g, at, vec3u(i, j, k))) {
          let m = n + i + g.row * (j + (g.cells.y + 1u) * k) - 1u - g.row * (g.cells.y + 2u);
          let v = vec3f(x[m], x[m + g.len], x[m + 2u * g.len]);${block}
        }
        a += ${String(perNode / 27)}u * g.row;
      }
    }
  }
  ${scale}
  ${USES[use].code}
}`;

/** The first step of the smoother, from 0. */
export const START = /* wgsl */ `
${GRID}
@group(0) @binding(0) var<uniform> g: Grid;
@group(0) @binding(4) var<storage, read> inverse: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(6) var<storage, read_write> d: array<f32>;
@group(0) @binding(7) var<storage, read_write> to: array<f32>;
@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) at: vec3u) {
  if (any(at > g.cells)) { return; }
  let n = node(g, at);
  let q = vec3f(b[n], b[n + g.len], b[n + 2u * g.len]);
  let m0 = vec3f(inverse[n], inverse[n + g.len], inverse[n + 2u * g.len]);
  let m1 = vec3f(inverse[n + 3u * g.len], inverse[n + 4u * g.len], inverse[n + 5u * g.len]);
  let step = g.add * vec3f(dot(m0, q), dot(vec3f(m0.y, m1.xy), q), dot(vec3f(m0.z, m1.yz), q));
  d[n] = step.x; d[n + g.len] = step.y; d[n + 2u * g.len] = step.z;
  to[n] = step.x; to[n + g.len] = step.y; to[n + 2u * g.len] = step.z;
}`;

const TRANSFER = /* wgsl */ `
${GRID}
struct Transfer { fine: Grid, coarse: Grid, halved: vec3u }
@group(0) @binding(0) var<uniform> t: Transfer;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(7) var<storage, read_write> to: array<f32>;
`;

export const RESTRICT = /* wgsl */ `
${TRANSFER}
@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) at: vec3u) {
  if (any(at > t.coarse.cells)) { return; }
  let middle = select(at, 2u * at, t.halved != vec3u(0));
  let low = middle - min(middle, t.halved);
  let high = min(middle + t.halved, t.fine.cells);
  var sum = vec3f(0);
  for (var k = low.z; k <= high.z; k++) {
    for (var j = low.y; j <= high.y; j++) {
      for (var i = low.x; i <= high.x; i++) {
        let child = vec3u(i, j, k);
        let w = select(vec3f(0.5), vec3f(1), child == middle);
        let n = node(t.fine, child);
        sum += w.x * w.y * w.z * vec3f(x[n], x[n + t.fine.len], x[n + 2u * t.fine.len]);
      }
    }
  }
  let n = node(t.coarse, at);
  to[n] = sum.x; to[n + t.coarse.len] = sum.y; to[n + 2u * t.coarse.len] = sum.z;
}`;

/** Adds to the finer grid; on the finest what is held stays 0. */
export const prolong = (finest: boolean): string => /* wgsl */ `
${TRANSFER}
${finest ? '@group(0) @binding(8) var<storage, read> held: array<u32>;' : ''}
@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) at: vec3u) {
  if (any(at > t.fine.cells)) { return; }
  let odd = at & t.halved;
  let low = at >> t.halved;
  let high = low + odd;
  let w = 1.0 / f32(1u << (odd.x + odd.y + odd.z));
  var sum = vec3f(0);
  for (var k = low.z; k <= high.z; k++) {
    for (var j = low.y; j <= high.y; j++) {
      for (var i = low.x; i <= high.x; i++) {
        let n = node(t.coarse, vec3u(i, j, k));
        sum += w * vec3f(x[n], x[n + t.coarse.len], x[n + 2u * t.coarse.len]);
      }
    }
  }
  let n = node(t.fine, at);
  ${finest ? 'sum = select(sum, vec3f(0), (vec3u(held[n]) & vec3u(1, 2, 4)) != vec3u(0));' : ''}
  to[n] += sum.x; to[n + t.fine.len] += sum.y; to[n + 2u * t.fine.len] += sum.z;
}`;

/** The coarsest grid: a product with the inverse matrix. */
export const DIRECT = /* wgsl */ `
${GRID}
@group(0) @binding(0) var<uniform> g: Grid;
@group(0) @binding(3) var<storage, read> matrix: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(7) var<storage, read_write> to: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let nodes = g.cells + vec3u(1);
  let count = nodes.x * nodes.y * nodes.z;
  if (id.x >= 3u * count) { return; }
  var entry = 3u * count * id.x;
  var sum = 0.0;
  for (var m = 0u; m < count; m++) {
    let n = node(g, vec3u(m % nodes.x, (m / nodes.x) % nodes.y, m / (nodes.x * nodes.y)));
    sum += dot(vec3f(matrix[entry], matrix[entry + 1u], matrix[entry + 2u]), vec3f(b[n], b[n + g.len], b[n + 2u * g.len]));
    entry += 3u;
  }
  let m = id.x / 3u;
  to[node(g, vec3u(m % nodes.x, (m / nodes.x) % nodes.y, m / (nodes.x * nodes.y))) + (id.x % 3u) * g.len] = sum;
}`;

/** Of the conjugate gradients on the finest grid. The first two come from the processor. */
const NUMBERS = /* wgsl */ `
struct Numbers { goal: f32, reduction: f32, alpha: f32, beta: f32, energy: f32, length: f32, stop: f32, iterations: f32, done: f32 }
@group(0) @binding(0) var<storage, read_write> s: Numbers;
`;

export const DIRECTION = /* wgsl */ `
${NUMBERS}
@group(0) @binding(1) var<storage, read> z: array<f32>;
@group(0) @binding(2) var<storage, read_write> p: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
  for (var i = local + 1024u * group.x; i < min(1024u * (group.x + 1u), arrayLength(&p)); i += 256u) { p[i] = z[i] + s.beta * p[i]; }
}`;

export const ADVANCE = /* wgsl */ `
${NUMBERS}
@group(0) @binding(1) var<storage, read> p: array<f32>;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> r: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
  for (var i = local + 1024u * group.x; i < min(1024u * (group.x + 1u), arrayLength(&x)); i += 256u) {
    x[i] += s.alpha * p[i];
    r[i] -= s.alpha * q[i];
  }
}`;

/** z·a, z·q and z·r in pieces of 4096 numbers. */
export const PRODUCTS = /* wgsl */ `
@group(0) @binding(1) var<storage, read> z: array<f32>;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> r: array<f32>;
@group(0) @binding(4) var<storage, read_write> pieces: array<vec4f>;
@group(0) @binding(5) var<storage, read> a: array<f32>;
var<workgroup> sums: array<vec3f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
  var sum = vec3f(0);
  for (var i = local + 4096u * group.x; i < min(4096u * (group.x + 1u), arrayLength(&z)); i += 64u) {
    sum += z[i] * vec3f(a[i], q[i], r[i]);
  }
  sums[local] = sum;
  workgroupBarrier();
  if (local != 0u) { return; }
  for (var i = 1u; i < 64u; i++) { sum += sums[i]; }
  pieces[group.x] = vec4f(sum, 0);
}`;

const TOTAL = /* wgsl */ `
@group(0) @binding(4) var<storage, read> pieces: array<vec4f>;
fn total() -> vec3f {
  var sum = vec3f(0);
  for (var i = 0u; i < arrayLength(&pieces); i++) { sum += pieces[i].xyz; }
  return sum;
}
`;

const ADDED = NUMBERS + TOTAL;

export const FIRST = /* wgsl */ `
${ADDED}
@compute @workgroup_size(1)
fn main() {
  let sum = total();
  s.length = sqrt(sum.x);
  s.stop = max(s.goal, s.reduction * s.length);
  s.energy = sum.z;
  s.beta = 0;
  s.iterations = 0;
  s.done = select(0.0, 1.0, s.length <= s.goal);
}`;

/** Here z of the products is the direction p. */
export const LENGTH = /* wgsl */ `
${ADDED}
@compute @workgroup_size(1)
fn main() {
  let curvature = total().y;
  // Once done, nothing changes any more.
  s.alpha = 0;
  if (s.done == 0 && curvature > 0) { s.alpha = s.energy / curvature; } else { s.done = 1; }
}`;

export const NEXT = /* wgsl */ `
${ADDED}
@compute @workgroup_size(1)
fn main() {
  if (s.done != 0) { return; }
  let sum = total();
  s.iterations += 1;
  s.beta = max(0.0, -s.alpha * sum.y / s.energy);
  s.energy = sum.z;
  s.done = select(0.0, 1.0, sqrt(sum.x) <= s.stop);
}`;

/** Of the two steps on a coarser grid, `cycle_twice` in `grid/multigrid.rs`. The solution is `second` · x + `first` · p. */
const STEPS = /* wgsl */ `
struct Steps { energy: f32, length: f32, first: f32, second: f32 }
@group(0) @binding(0) var<storage, read_write> s: Steps;
`;

/** After x·b and x·Kx */
export const FIRST_STEP = /* wgsl */ `
${STEPS}
${TOTAL}
@compute @workgroup_size(1)
fn main() {
  let sum = total();
  s.energy = sum.y;
  s.length = 0;
  if (sum.y > 0) { s.length = sum.x / sum.y; }
}`;

/** Keeps x as p and takes its forces from b. */
export const TAKE = /* wgsl */ `
${STEPS}
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> kx: array<f32>;
@group(0) @binding(3) var<storage, read_write> p: array<f32>;
@group(0) @binding(4) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
  for (var i = local + 1024u * group.x; i < min(1024u * (group.x + 1u), arrayLength(&x)); i += 256u) {
    p[i] = x[i];
    b[i] -= s.length * kx[i];
  }
}`;

/** After x·b, x·Kp and x·Kx */
export const SECOND_STEP = /* wgsl */ `
${STEPS}
${TOTAL}
@compute @workgroup_size(1)
fn main() {
  let sum = total();
  var overlap = 0.0;
  if (s.energy > 0) { overlap = sum.y / s.energy; }
  let left = sum.z - overlap * overlap * s.energy;
  s.second = 0;
  if (left > 0) { s.second = sum.x / left; }
  s.first = s.length - s.second * overlap;
}`;

export const JOIN = /* wgsl */ `
${STEPS}
@group(0) @binding(1) var<storage, read> p: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
  for (var i = local + 1024u * group.x; i < min(1024u * (group.x + 1u), arrayLength(&x)); i += 256u) { x[i] = s.second * x[i] + s.first * p[i]; }
}`;
