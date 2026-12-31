/// <reference lib="webworker" />
/** Runs the solver on the graphics card, for a core that waits meanwhile. Both work on the memory of the core. */
import { PROFILE, type Profile } from './graphics-profile';
import { messageOf } from './issue';
import {
  ADVANCE, cells, DIRECT, DIRECTION, FIRST, FIRST_STEP, gather, HALVE, HALVED, JOIN, LENGTH, NEXT, PRODUCTS, prolong, RESTRICT, SECOND_STEP, SPRINGS, START, stencil, TAKE, type Weights,
} from './graphics-shaders';

declare const self: DedicatedWorkerGlobalScope;

export interface GraphicsStart {
  readonly memory: WebAssembly.Memory;
  /** A word that turns from 0 to 1, or to 2 for a failure, then at 8 the two numbers of an answer. */
  readonly answer: SharedArrayBuffer;
}
export type GraphicsCall = { readonly set: Float64Array } | { readonly solve: Float64Array };
export type GraphicsState = { readonly name: string; readonly software: boolean } | { readonly error: string };

/** One level as `core/topo-wasm/src/graphics.rs` describes it. */
interface Grid {
  readonly cells: readonly [number, number, number];
  readonly row: number;
  readonly len: number;
  readonly halved: readonly [number, number, number];
  readonly matrix: number;
  readonly inverse: number;
  readonly steps: readonly [readonly [number, number], readonly [number, number]];
  readonly twice: boolean;
}

interface Level {
  readonly grid: Grid;
  readonly buffers: Record<'b' | 'd' | 'r' | 'inverse' | 'matrix' | 'even' | 'odd', GPUBuffer>;
  /** With the numbers of the first and of the second step of the smoother. */
  readonly uniforms: readonly [GPUBuffer, GPUBuffer];
  readonly transfer: GPUBuffer;
  /** For the two steps, where there are two: the matrix of the core, the first and the forces that belong to it, sums and numbers. */
  readonly twice: Record<'matrix' | 'p' | 'kp' | 'pieces' | 'numbers', GPUBuffer> | null;
}

interface Pass {
  readonly name: string;
  readonly pipeline: GPUComputePipeline;
  readonly group: GPUBindGroup;
  readonly count: readonly [number, number, number];
}

interface Plan {
  readonly shape: string;
  readonly levels: readonly Level[];
  readonly buffers: Record<'density' | 'weights' | 'sprung' | 'springs' | 'held' | 'element' | 'forces' | 'matrix' | 'z' | 'p' | 'q' | 'x' | 'numbers' | 'back', GPUBuffer>;
  /** Turn `matrix`, or that of `twice`, into that of each level between the finest and the coarsest. It has to be in `matrix` one after the other. */
  readonly halve: readonly Pass[];
  readonly first: readonly Pass[];
  readonly iteration: readonly Pass[];
}

/** By the WebGPU standard; the types of TypeScript lack these numbers. */
const [MAP_READ, COPY_SRC, COPY_DST, UNIFORM, STORAGE] = [0x1, 0x4, 0x8, 0x40, 0x80];
const READ = 1;

const HEAD = 13;
const WEIGHTS: readonly Weights[] = ['none', 'shares', 'stiffness'];
const PER_GRID = 15;
const NUMBERS_BYTES = 48;
/** Iterations per submission: a system may reset a card that works on one for seconds. */
const AT_ONCE = 8;

function readGrids(numbers: Float64Array): Grid[] {
  return Array.from({ length: (numbers.length - HEAD) / PER_GRID }, (_, i) => {
    const [nx = 0, ny = 0, nz = 0, row = 0, len = 0, hx = 0, hy = 0, hz = 0, matrix = 0, inverse = 0, k0 = 0, a0 = 0, k1 = 0, a1 = 0, twice = 0] =
      numbers.subarray(HEAD + PER_GRID * i);
    return { cells: [nx, ny, nz], row, len, halved: [hx, hy, hz], matrix, inverse, steps: [[k0, a0], [k1, a1]], twice: twice !== 0 };
  });
}

/** Groups of 16 × 4 nodes. */
const over = ({ cells: [nx, ny, nz] }: Grid): [number, number, number] => [(nx + 1) / 16, (ny + 1) / 4, nz + 1];

function compute(encoder: GPUCommandEncoder, passes: readonly Pass[]): void {
  const commands = encoder.beginComputePass();
  for (const { pipeline, group, count } of passes) {
    commands.setPipeline(pipeline);
    commands.setBindGroup(0, group);
    commands.dispatchWorkgroups(...count);
  }
  commands.end();
}

/** Of the sums of `PRODUCTS`. */
const piecesLength = (length: number): number => 4 * Math.ceil(length / 4096);
const nodesOf = ({ cells: [nx, ny, nz] }: Grid): number => (nx + 1) * (ny + 1) * (nz + 1);
/** Of `System.weights`. */
const weightsLength = ({ cells: [nx, ny, nz] }: Grid): number => 8 * 8 * Math.ceil(nx / 8) * ny * nz;
const matrixLength = ({ cells: [, ny, nz], row }: Grid, perNode = 243): number => perNode * row * (ny + 1) * (nz + 1);

function gridNumbers({ cells, row, len }: Grid, [keep, add]: readonly [number, number]): ArrayBuffer {
  const bytes = new ArrayBuffer(32);
  new Uint32Array(bytes).set([...cells, row, len]);
  new Float32Array(bytes, 20, 2).set([keep, add]);
  return bytes;
}

function transferNumbers(fine: Grid, coarse: Grid): Uint32Array<ArrayBuffer> {
  const numbers = new Uint32Array(20);
  numbers.set([...fine.cells, fine.row, fine.len], 0);
  numbers.set([...coarse.cells, coarse.row, coarse.len], 8);
  numbers.set(fine.halved, 16);
  return numbers;
}

function createSolver(device: GPUDevice, memory: WebAssembly.Memory) {
  const pipelines = new Map<string, GPUComputePipeline>();
  let plan: Plan | null = null;
  /** How many iterations the calls since the last `set` took, and those before it: the design changes slowly. */
  let taken: number[] = [];
  let expected: number[] = [];

  const pipeline = (code: string): GPUComputePipeline => {
    const known = pipelines.get(code) ?? device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }) } });
    pipelines.set(code, known);
    return known;
  };
  const pass = (name: string, code: string, count: readonly number[], bindings: Record<number, GPUBuffer>): Pass => {
    const p = pipeline(code);
    const entries = Object.entries(bindings).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } }));
    const [x = 1, y = 1, z = 1] = count;
    return { name, pipeline: p, group: device.createBindGroup({ layout: p.getBindGroupLayout(0), entries }), count: [x, y, z].map((n) => Math.ceil(n)) as [number, number, number] };
  };
  const storage = (length: number) => device.createBuffer({ size: 4 * length, usage: STORAGE | COPY_DST | COPY_SRC });
  const uniform = (size: number) => device.createBuffer({ size, usage: UNIFORM | COPY_DST });
  const floats = (at: number, length: number) => new Float32Array(memory.buffer, at, length);

  function build(shape: string, grids: readonly Grid[], direct: number, weights: Weights, sprung: number): Plan {
    const [top] = grids;
    if (!top) throw new Error('no grid');
    const size = 3 * top.len;
    const buffers: Plan['buffers'] = {
      density: storage(top.len), weights: storage(weights === 'none' ? 1 : weightsLength(top)), sprung: storage(Math.max(1, sprung)), springs: storage(Math.max(1, 192 * sprung)),
      held: storage(top.len), element: uniform(32), forces: storage(24 * top.cells[0] * top.cells[1] * top.cells[2]),
      matrix: storage(Math.max(1, ...grids.slice(1, -1).map((grid) => (grid.twice ? 0 : matrixLength(grid))))),
      z: storage(size), p: storage(size), q: storage(size), x: storage(size), numbers: storage(NUMBERS_BYTES / 4),
      back: device.createBuffer({ size: NUMBERS_BYTES + 4 * size, usage: MAP_READ | COPY_DST }),
    };
    const levels = grids.map((grid, l): Level => {
      const vector = () => storage(3 * grid.len);
      return {
        grid,
        buffers: {
          b: vector(), d: vector(), r: vector(), even: vector(), odd: l === 0 ? buffers.z : vector(), inverse: storage(6 * grid.len),
          matrix: storage(l === 0 ? 1 : l === grids.length - 1 ? direct : matrixLength(grid, HALVED)),
        },
        uniforms: [uniform(32), uniform(32)],
        transfer: uniform(80),
        twice: grid.twice ? { matrix: storage(matrixLength(grid)), p: vector(), kp: vector(), pieces: storage(piecesLength(3 * grid.len)), numbers: storage(4) } : null,
      };
    });
    const { density, held, element, forces } = buffers;
    const apply = (l: number, { grid, buffers: { matrix }, uniforms, twice }: Level, use: Parameters<typeof stencil>[0], step: 0 | 1, x: GPUBuffer, more: Record<number, GPUBuffer>): Pass[] => {
      const name = `${use} ${String(l)}`;
      if (l > 0) return [pass(name, stencil(use), over(grid), { 0: uniforms[step], 1: x, 3: use === 'product' && twice ? twice.matrix : matrix, ...more })];
      return [
        pass('cells', cells(weights), over(grid), { 0: uniforms[step], 1: x, 2: element, ...(weights !== 'stiffness' && { 3: density }), ...(weights !== 'none' && { 4: buffers.weights }), 7: forces }),
        ...(sprung ? [pass('springs', SPRINGS, [sprung / 64], { 0: uniforms[step], 1: x, 3: buffers.sprung, 4: buffers.springs, 7: forces })] : []),
        pass(name, gather(use), over(grid), { 0: uniforms[step], ...(use === 'smooth' && { 1: x }), 3: forces, 8: held, ...more }),
      ];
    };

    const products = (x: GPUBuffer, [a, q, r]: readonly [GPUBuffer, GPUBuffer, GPUBuffer], length: number, pieces: GPUBuffer) =>
      pass('products', PRODUCTS, [length / 4096], { 1: x, 2: q, 3: r, 4: pieces, 5: a });

    /** The solution ends in `odd`. */
    const cycle = (l: number): Pass[] => {
      const [level, next] = [levels[l], levels[l + 1]];
      if (!level) return [];
      const { grid, uniforms, transfer, buffers: { b, d, r, even, odd, inverse, matrix } } = level;
      if (!next) return [pass('direct', DIRECT, [(3 * nodesOf(grid)) / 64], { 0: uniforms[0], 3: matrix, 5: b, 7: odd })];
      const smooth = (step: 0 | 1, from: GPUBuffer, to: GPUBuffer) => apply(l, level, 'smooth', step, from, { 4: inverse, 5: b, 6: d, 7: to });
      return [
        pass(`start ${String(l)}`, START, over(grid), { 0: uniforms[0], 4: inverse, 5: b, 6: d, 7: even }),
        ...smooth(1, even, odd),
        ...apply(l, level, 'residual', 0, odd, { 5: b, 7: r }),
        pass(`restrict ${String(l)}`, RESTRICT, over(next.grid), { 0: transfer, 1: r, 7: next.buffers.b }),
        ...(next.twice ? cycleTwice(l + 1, next, next.twice) : cycle(l + 1)),
        pass(`prolong ${String(l)}`, prolong(l === 0), over(grid), { 0: transfer, 1: next.buffers.odd, 7: odd, ...(l === 0 && { 8: held }) }),
        ...smooth(0, odd, even),
        ...smooth(1, even, odd),
      ];
    };

    /** As `cycle`, and uses up `b`. */
    const cycleTwice = (l: number, level: Level, { p, kp, pieces, numbers }: NonNullable<Level['twice']>): Pass[] => {
      const { b, r: kx, odd: x } = level.buffers;
      const length = 3 * level.grid.len;
      return [
        ...cycle(l),
        ...apply(l, level, 'product', 0, x, { 7: kp }),
        products(x, [b, kp, kp], length, pieces),
        pass(`steps ${String(l)}`, FIRST_STEP, [1], { 0: numbers, 4: pieces }),
        pass(`steps ${String(l)}`, TAKE, [length / 1024], { 0: numbers, 1: x, 2: kp, 3: p, 4: b }),
        ...cycle(l),
        ...apply(l, level, 'product', 0, x, { 7: kx }),
        products(x, [b, kp, kx], length, pieces),
        pass(`steps ${String(l)}`, SECOND_STEP, [1], { 0: numbers, 4: pieces }),
        pass(`steps ${String(l)}`, JOIN, [length / 1024], { 0: numbers, 1: p, 2: x }),
      ];
    };

    const [level] = levels;
    if (!level) throw new Error('no grid');
    const { z, p, q, x, numbers } = buffers;
    const { b: r } = level.buffers;
    const pieces = storage(piecesLength(size));
    const add = (code: string) => pass('numbers', code, [1], { 0: numbers, 4: pieces });
    const correction = [...cycle(0), products(z, [z, q, r], size, pieces)];
    return {
      shape, levels, buffers,
      halve: levels.slice(1, -1).map(({ grid, uniforms, twice, buffers: { matrix } }) => pass('halve', HALVE, over(grid), { 0: uniforms[0], 3: (twice ?? buffers).matrix, 7: matrix })),
      first: [...correction, add(FIRST)],
      iteration: [
        pass('direction', DIRECTION, [size / 1024], { 0: numbers, 1: z, 2: p }),
        ...apply(0, level, 'product', 0, p, { 7: q }),
        products(p, [p, q, r], size, pieces),
        add(LENGTH),
        pass('advance', ADVANCE, [size / 1024], { 0: numbers, 1: p, 2: q, 3: x, 4: r }),
        ...correction,
        add(NEXT),
      ],
    };
  }

  function destroy({ levels, buffers }: Plan): void {
    for (const level of levels) [...Object.values(level.buffers), ...level.uniforms, level.transfer, ...Object.values(level.twice ?? {})].forEach((b) => { b.destroy(); });
    Object.values(buffers).forEach((b) => { b.destroy(); });
  }

  async function checked(work: () => void): Promise<void> {
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    work();
    const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
    const error = errors.find((e) => e !== null);
    if (error) throw new Error(error.message);
  }

  async function set(numbers: Float64Array): Promise<void> {
    const [sx = 1, sy = 1, sz = 1, poisson = 0, epsilon = 0, density = 0, held = 0, direct = 0, kind = 0, weights = 0, sprung = 0, sprungCells = 0, springs = 0] = numbers;
    const grids = readGrids(numbers);
    const last = grids.at(-1);
    if (!last) throw new Error('no grid');
    const directLength = (3 * nodesOf(last)) ** 2;
    const most = Math.max(24 * (grids[0]?.cells ?? []).reduce((a, b) => a * b, 1), 192 * sprung, directLength, ...grids.slice(1, -1).map((grid) => matrixLength(grid)), 6 * (grids[0]?.len ?? 0));
    if (4 * most > device.limits.maxStorageBufferBindingSize) throw new Error('the grid is too large for this graphics card');
    await checked(() => {
      const shape = JSON.stringify([kind, sprung, grids.map(({ cells, halved }) => [cells, halved])]);
      if (plan?.shape !== shape) {
        if (plan) destroy(plan);
        plan = null; // if building fails
        plan = build(shape, grids, directLength, WEIGHTS[kind] ?? 'none', sprung);
        expected = [];
        taken = [];
      }
      const { levels, buffers, halve } = plan;
      const { queue } = device;
      const volume = (sx * sy * sz) / 8;
      queue.writeBuffer(buffers.element, 0, Float32Array.of(
        1 / sx, 1 / sy, 1 / sz, (volume * poisson) / ((1 + poisson) * (1 - 2 * poisson)), volume / (2 * (1 + poisson)), epsilon, 1 - epsilon,
      ));
      const { len } = grids[0] ?? last;
      queue.writeBuffer(buffers.density, 0, floats(density, len));
      queue.writeBuffer(buffers.held, 0, new Uint32Array(memory.buffer, held, len));
      if (kind) queue.writeBuffer(buffers.weights, 0, floats(weights, weightsLength(grids[0] ?? last)));
      if (sprung) {
        queue.writeBuffer(buffers.sprung, 0, new Uint32Array(memory.buffer, sprungCells, sprung));
        queue.writeBuffer(buffers.springs, 0, floats(springs, 192 * sprung));
      }
      for (const [l, { buffers: to, uniforms, transfer, twice }] of levels.entries()) {
        const [grid, next] = [grids[l] ?? last, grids[l + 1]];
        queue.writeBuffer(uniforms[0], 0, gridNumbers(grid, grid.steps[0]));
        queue.writeBuffer(uniforms[1], 0, gridNumbers(grid, grid.steps[1]));
        if (next) queue.writeBuffer(transfer, 0, transferNumbers(grid, next));
        queue.writeBuffer(to.inverse, 0, floats(grid.inverse, 6 * grid.len));
        if (!next) queue.writeBuffer(to.matrix, 0, floats(direct, directLength));
        else if (l > 0) {
          queue.writeBuffer((twice ?? buffers).matrix, 0, floats(grid.matrix, matrixLength(grid)));
          const encoder = device.createCommandEncoder();
          compute(encoder, halve.slice(l - 1, l));
          queue.submit([encoder.finish()]);
        }
      }
    });
    if (taken.length > 0) expected = taken;
    taken = [];
  }

  async function solve(numbers: Float64Array): Promise<[number, number]> {
    if (!plan) throw new Error('nothing to solve');
    const { levels, buffers, first, iteration } = plan;
    const [r0 = 0, r1 = 0, r2 = 0, x0 = 0, x1 = 0, x2 = 0, goal = 0, reduction = 1] = numbers;
    const [level] = levels;
    if (!level) throw new Error('no grid');
    const { len } = level.grid;
    const { queue } = device;
    [r0, r1, r2].forEach((at, c) => { queue.writeBuffer(level.buffers.b, 4 * len * c, floats(at, len)); });
    queue.writeBuffer(buffers.numbers, 0, Float32Array.of(Math.min(goal, 3e38), reduction, 0, 0, 0, 0, 0, 0, 0));
    let planned = goal === Infinity ? 0 : Math.max(1, expected[taken.length] ?? 6);
    for (let start = true; ; start = false) {
      let encoder = device.createCommandEncoder();
      if (start) {
        encoder.clearBuffer(buffers.x);
        encoder.clearBuffer(buffers.p);
        compute(encoder, first);
      }
      for (let i = 0; i < planned; i++) {
        compute(encoder, iteration);
        if (i % AT_ONCE === AT_ONCE - 1) {
          queue.submit([encoder.finish()]);
          encoder = device.createCommandEncoder();
        }
      }
      encoder.copyBufferToBuffer(buffers.numbers, 0, buffers.back, 0, NUMBERS_BYTES - 12);
      encoder.copyBufferToBuffer(buffers.x, 0, buffers.back, NUMBERS_BYTES, 12 * len);
      queue.submit([encoder.finish()]);
      await buffers.back.mapAsync(READ);
      const back = buffers.back.getMappedRange();
      const [, , , , , length = NaN, , iterations = 0, done = 1] = new Float32Array(back, 0, 9);
      const finished = done !== 0 || goal === Infinity || Number.isNaN(length) || iterations > 1000;
      if (finished) [x0, x1, x2].forEach((at, c) => { floats(at, len).set(new Float32Array(back, NUMBERS_BYTES + 4 * len * c, len)); });
      buffers.back.unmap();
      if (finished) {
        if (goal !== Infinity) taken.push(iterations);
        return [length, iterations];
      }
      planned = 2;
    }
  }

  /** Repeats each step until it takes long enough to be measured by the clock. */
  async function profile(): Promise<Profile> {
    if (!plan) throw new Error('nothing to measure');
    const time = async (encode: (encoder: GPUCommandEncoder, repeats: number) => void): Promise<number> => {
      // The first use includes the translation of the program.
      for (let repeats = 1; ; repeats *= 4) {
        const encoder = device.createCommandEncoder();
        encode(encoder, repeats);
        const start = performance.now();
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        const ms = performance.now() - start;
        if (repeats > 1 && (ms > 40 || repeats > 4000)) return ms / repeats;
      }
    };
    const measure = async (passes: readonly Pass[]): Promise<[string, number][]> => {
      const times: [string, number][] = [];
      for (const step of passes) {
        times.push([step.name, await time((encoder, repeats) => { compute(encoder, Array.from({ length: repeats }, () => step)); })]);
      }
      return times;
    };
    const steps = await measure(plan.iteration);
    const from = plan.levels[1]?.twice?.matrix ?? plan.buffers.z;
    const to = storage(from.size / 4);
    const ms = await time((encoder, repeats) => {
      for (let i = 0; i < repeats; i++) encoder.copyBufferToBuffer(from, 0, to, 0, from.size);
    });
    to.destroy();
    return { steps, copyGBPerSecond: (2 * from.size) / ms / 1e6 };
  }
  return { set, solve, profile };
}

self.onmessage = async ({ data: { memory, answer } }: MessageEvent<GraphicsStart>) => {
  const post = (state: GraphicsState) => { self.postMessage(state); };
  const word = new Int32Array(answer, 0, 1);
  const numbers = new Float64Array(answer, 8, 2);
  try {
    // Not in every browser, whatever the types say.
    const gpu = self.navigator.gpu as GPU | undefined;
    const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error(gpu ? 'the browser offers no graphics card for computing' : 'this browser has no WebGPU');
    const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
    const device = await adapter.requestDevice({ requiredFeatures: adapter.features.has('shader-f16') ? ['shader-f16'] : [], requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
    let failure = '';
    void device.lost.then(({ message }) => { failure ||= message || 'the graphics card was lost'; });
    device.onuncapturederror = ({ error }) => { failure ||= error.message; };
    const solver = createSolver(device, memory);
    self.onmessage = async ({ data }: MessageEvent<GraphicsCall>) => {
      let state = 1;
      try {
        if (failure) throw new Error(failure);
        if ('set' in data) await solver.set(data.set);
        else numbers.set(await solver.solve(data.solve));
      } catch (e) {
        console.warn(`graphics card: ${messageOf(e)}`);
        state = 2;
      }
      Atomics.store(word, 0, state);
      Atomics.notify(word, 0);
    };
    const channel = new BroadcastChannel(PROFILE);
    channel.onmessage = ({ data }: MessageEvent<unknown>) => {
      if (data === 'measure') void solver.profile().then((result) => { channel.postMessage(result); }, (e: unknown) => { channel.postMessage({ error: messageOf(e) }); });
    };
    const { vendor, architecture, description, isFallbackAdapter } = adapter.info;
    const software = isFallbackAdapter || /swiftshader|llvmpipe|lavapipe|basic render/i.test(`${vendor} ${architecture} ${description}`);
    post({ software, name: [vendor, architecture, description].filter(Boolean).join(' ') || 'unnamed graphics card' });
  } catch (e) {
    post({ error: messageOf(e) });
  }
};
