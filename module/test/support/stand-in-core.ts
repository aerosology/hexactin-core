/**
 * The exports of the core that the engine uses, to test what lies between core and page. Stricter than the core: freed or
 * rewritten memory is filled with `POISON`, a freed object refuses every call, and `alive` names what was not freed. Its numbers
 * are made up, but depend on the run so far like those of the solver.
 */
import type { CoreApi, LoadedCore } from '../../src/core-load';

export const POISON = -9;
const PAGE = 65_536;

const error = (name: string, message: string): Error => Object.assign(new Error(message), { name });
const noLoad = () => error('bad-input', 'there is no load: add a force');

export interface StandIn {
  readonly core: LoadedCore;
  readonly alive: () => string[];
  readonly given: unknown[][];
}

export interface StandInOptions {
  readonly shared: boolean;
  readonly stepMs?: number;
  /** The same for each of the two steps that place a part. */
  readonly placeMs?: number;
  /** The memory suffices for the design, but not for its stress. */
  readonly noRoom?: boolean;
  /** The solver finds no solution for the finished part. */
  readonly unsolved?: boolean;
  /** Free to choose among so many threads, which change nothing here. */
  readonly mostThreads?: number;
  /** Solves on a graphics card that takes so many milliseconds for each system. They count as waited, but the step takes no longer. */
  readonly cardMs?: number;
  /** The card leaves each system to the processor. */
  readonly cardGivesUp?: boolean;
  /** What the mean of the stress adds to `stepMs` in an evaluation, and the stress of the finished part */
  readonly meanMs?: number;
  readonly finishedMs?: number;
}

/** `rest` fills in what the stand-in does not replace: a real core, or nothing. */
export function createStandIn({ shared, stepMs = 0, placeMs = stepMs, noRoom = false, unsolved = false, mostThreads, cardMs, cardGivesUp = false, meanMs = 0, finishedMs = 0 }: StandInOptions, rest: Partial<CoreApi> = {}): StandIn {
  const memory = new WebAssembly.Memory({ initial: 1, maximum: 1000, shared });
  const cancelWord = new Int32Array(memory.buffer, 0, 1);
  let used = 16;
  const live = new Set<Tracked>();
  const given: unknown[][] = [];
  let waited = 0;

  /** Nothing is used twice, so a late reader finds the poison. */
  function allocate(length: number): number {
    const at = used;
    used += 4 * length;
    if (used > memory.buffer.byteLength) memory.grow(Math.ceil((used - memory.buffer.byteLength) / PAGE));
    return at;
  }

  function compute(id: number, ms = stepMs): void {
    const end = performance.now() + ms;
    do {
      if (Atomics.load(new Int32Array(memory.buffer, 0, 1), 0) === id) throw error('cancelled', 'cancelled');
    } while (performance.now() < end);
  }

  class Tracked {
    constructor() {
      live.add(this);
    }
    protected use(): void {
      if (!live.has(this)) throw new Error(`${this.constructor.name} was used after it was freed`);
    }
    free(): void {
      this.use();
      live.delete(this);
    }
  }

  class RoughlyMoved extends Tracked {
    constructor(readonly displacement: Float32Array, readonly left: Float32Array) {
      super();
    }
  }

  class PlacedPart extends Tracked {
    constructor(readonly volumes: Float32Array, readonly filled: Float32Array) { super(); }
  }

  class GridProblem extends Tracked {
    readonly cells: number;
    readonly nodes: number;
    loads = 0;
    outputs = 0;
    constructor(cells: Uint32Array) {
      super();
      this.cells = cells.reduce((n, c) => n * c, 1);
      this.nodes = cells.reduce((n, c) => n * (c + 1), 1);
    }
    fix() { this.use(); }
    load() { this.use(); this.loads++; }
    spring() { this.use(); }
    output() { this.use(); this.outputs++; }
    solid() { this.use(); }
    void() { this.use(); }
    keep_symmetric(chosen: Uint8Array) { this.use(); given.push(['symmetric', chosen]); }
    /** Mirrored in x without its loads, in y with them, in z with them reversed. */
    symmetries() { this.use(); return Uint8Array.of(1, 2, 3, ...Array<number>(9).fill(0)); }
  }

  class PartProblem extends Tracked {
    readonly cells: number;
    readonly nodes: number;
    loads = 0;
    cases = 0;
    turning = 0;
    bolts = 0;
    outputs = 0;
    private taken = false;
    withMesh = false;
    constructor(points: Float64Array, triangles: Uint32Array, cells: Uint32Array, ...rest: unknown[]) {
      super();
      this.cells = cells.reduce((n, c) => n * c, 1);
      this.nodes = cells.reduce((n, c) => n * (c + 1), 1);
      given.push(['part', points, triangles, cells, ...rest]);
    }
    private add(...call: unknown[]) {
      this.use();
      given.push(call);
    }
    body_force(...a: unknown[]) { this.add('body-force', ...a); }
    fix(...a: unknown[]) { this.add('fix', ...a); }
    within(...a: unknown[]) { this.add('within', ...a); }
    between(...a: unknown[]) { this.add('between', ...a); }
    force(...a: unknown[]) { this.add('force', ...a); this.loads++; }
    force_at(...a: unknown[]) { this.add('force-at', ...a); this.loads++; }
    turning_force(...a: unknown[]) { this.add('turning', ...a); this.loads++; this.turning++; }
    spring(...a: unknown[]) { this.add('spring', ...a); }
    output(...a: unknown[]) { this.add('output', ...a); this.outputs++; }
    bolt(...a: unknown[]) { this.add('bolt', ...a); this.bolts++; }
    solid(...a: unknown[]) { this.add('solid', ...a); }
    void(...a: unknown[]) { this.add('void', ...a); }
    zone_in_box(...a: unknown[]) { this.add('box', ...a); }
    zone_in_cylinder(...a: unknown[]) { this.add('cylinder', ...a); }
    zone_in_cone(...a: unknown[]) { this.add('cone', ...a); }
    zone_inside(...a: unknown[]) { this.add('inside', ...a); }
    act_together(...a: unknown[]) { this.add('together', ...a); this.cases++; }
    worst() { this.add('worst'); }
    on_mesh(...a: unknown[]) { this.add('mesh', ...a); this.withMesh = true; }
    keep_symmetric(...a: unknown[]) { this.add('symmetric', ...a); }
    mirror_each() { this.add('each'); }
    half(...a: unknown[]) { this.add('half', ...a); }
    /** Mirrored in x also with its loads, in y without them, in z with some of them kept and others reversed. */
    symmetries(id: number) { this.use(); compute(id); return Uint8Array.of(2, 1, 4, ...Array<number>(9).fill(0)); }
    mesh_symmetries(id: number, chosen: Uint8Array) { this.use(); compute(id); return chosen.map((n) => 2 - n); }
    mesh_file(id: number, ...a: unknown[]) { this.add('file', ...a); compute(id); return Uint8Array.of(1, 2, 3); }
    take() {
      this.use();
      if (this.taken) throw error('bad-input', 'another job has taken this part');
      this.taken = true;
    }
  }

  class OptimizationParameters extends Tracked {
    volume_fraction = 0;
    penalty = 0;
    epsilon = 0;
    filter_radius = 0;
    move_limit = 0;
    beta_interval = 0;
    beta_max = 0;
    max_iterations = 0;
    tolerance = 0;
    max_compliance: number | undefined;
    max_displacement: number | undefined;
    max_stress: number | undefined;
    conservatism: number | undefined;
    bending_modes = false;
    for_evaluation = false;
    coarse_iterations: number | undefined;
    near_material: number | undefined;
    from: { design?: Float64Array; iterations: number; beta: number; contact?: Uint8Array | undefined; asymptotes?: Float64Array | undefined; finished?: Float64Array | undefined } = { iterations: 0, beta: 1 };
    go_on_from(design: Float64Array, iterations: number, beta: number, contact?: Uint8Array, asymptotes?: Float64Array, finished?: Float64Array) {
      this.from = { design, iterations, beta, contact, asymptotes, finished };
    }
    keeps_best = false;
    /** The number of its iteration */
    kept: number | undefined;
    keep(iteration: OptimizationIteration, density: Float64Array, contact?: Uint8Array) {
      given.push(['kept', iteration.number, iteration.displacement, density, contact]);
      this.kept = iteration.number;
    }
  }

  class OptimizationIteration extends Tracked {
    readonly compliance: number;
    readonly volume = 0.5;
    readonly change: number;
    readonly solver_iterations = 10;
    constructor(readonly number = 0, readonly beta = 0, tolerance = 0, readonly output?: number, readonly displacement?: number, readonly stress?: number) {
      super();
      this.compliance = 1 + 1 / number;
      this.change = number >= 1000 ? tolerance / 2 : 1;
    }
  }

  class KeptDesign extends Tracked {
    constructor(private readonly of: () => OptimizationIteration, readonly density: Float64Array, readonly contact: Uint8Array) { super(); }
    /** Each time a new one, as the real one */
    get iteration() { return this.of(); }
  }

  class SolidPart extends Tracked {
    constructor(readonly stress: Float32Array, readonly displacement: Float32Array, readonly output: number | undefined, readonly effects: Float64Array) {
      super();
    }
  }

  class Evaluated extends Tracked {
    readonly volume = 0.5;
    readonly solver_iterations = 10;
    constructor(
      readonly compliances: Float64Array, readonly compliance_changes: Float64Array[], readonly volume_change: Float64Array,
      readonly stresses: Float64Array, readonly stress_changes: Float64Array[],
    ) {
      super();
    }
  }

  class OptimizationJob extends Tracked {
    private readonly at: number;
    private readonly count: number;
    private values: Float64Array;
    /** Like the start vectors of the solver: no saved state has it. */
    private memory = 0.1;
    private done: number;
    private b: number;
    private own = false;
    private limit: number;
    private readonly tolerance: number;
    /** Steps before the first iteration: one places the part, another creates the optimization. */
    private before = 0;
    private refusal: Error | null = null;
    private withMesh = false;
    private isNear = false;
    private holds = new Uint8Array();
    private effects = new Float64Array();
    private readonly mechanism: boolean;
    private readonly light: boolean;
    private readonly safe: boolean;
    private readonly softer: Float64Array;
    /** The best design is that of the second iteration. */
    private best: number | undefined;
    private showsBest = false;
    private readonly keeps: boolean;
    private solve: () => void = () => undefined;
    static on_part(id: number, problem: PartProblem, p: OptimizationParameters) {
      problem.take();
      if (p.coarse_iterations !== undefined) given.push(['coarse', p.coarse_iterations, ...(p.near_material === undefined ? [] : [p.near_material])]);
      const { design, contact } = p.from;
      const job = new OptimizationJob(id, { cells: problem.cells, nodes: problem.nodes, loads: problem.cases || 1, outputs: problem.outputs, turning: problem.turning }, p);
      job.holds = Uint8Array.from({ length: problem.bolts }, (_, i) => i % 2);
      if (design && String(contact ?? '') !== String(job.holds)) throw error('bad-input', 'the saved design does not fit');
      job.before = 2;
      job.isNear = p.near_material !== undefined;
      job.withMesh = problem.withMesh;
      job.effects = Float64Array.of(...Array<number>(10).fill(0), 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9);
      if (!problem.loads) job.refusal = noLoad();
      return job;
    }
    constructor(private id: number, problem: { cells: number; nodes: number; loads: number; outputs: number; turning?: number }, p: OptimizationParameters) {
      const { design, iterations, beta, asymptotes, finished } = p.from;
      if (!problem.loads) throw noLoad();
      if (Boolean(problem.turning) !== (p.conservatism !== undefined)) throw error('bad-input', 'forces of uncertain direction need a conservatism');
      if (problem.outputs > 0 !== (p.max_compliance !== undefined)) throw error('bad-input', 'a mechanism needs a limit of its compliance');
      const startsAnew = p.max_stress !== undefined && !asymptotes?.length;
      if (!startsAnew && (asymptotes?.length ?? 0) !== ((problem.outputs || p.max_displacement !== undefined || p.max_stress !== undefined) && iterations ? 4 * problem.cells : 0)) throw error('bad-input', 'the saved design does not fit');
      if (finished && finished.length !== problem.loads) throw error('bad-input', 'the saved design does not fit');
      super();
      this.mechanism = problem.outputs > 0;
      this.light = p.max_displacement !== undefined;
      this.safe = p.max_stress !== undefined;
      this.softer = finished ?? new Float64Array(this.light || this.safe ? problem.loads : 0).fill(0.8);
      this.keeps = p.keeps_best;
      this.best = p.kept;
      this.values = design?.slice() ?? new Float64Array(problem.cells).fill(p.volume_fraction);
      this.done = iterations;
      this.b = beta;
      this.limit = p.max_iterations;
      this.tolerance = p.tolerance;
      this.count = problem.nodes;
      this.at = allocate(problem.nodes);
    }
    /** Before the optimization exists only `step` and `last` answer. */
    private running() {
      this.use();
      if (this.before > 0) throw new Error('the optimization has not started yet');
    }
    private shown() { return new Float32Array(memory.buffer, this.at, this.count); }
    step(): boolean {
      this.use();
      if (this.before > 0) {
        compute(this.id, placeMs);
        if (this.refusal) throw this.refusal;
        this.before--;
        return false;
      }
      this.showsBest = false;
      if (this.done >= this.limit) return true;
      compute(this.id);
      this.solve();
      this.done++;
      if (this.keeps && this.done === 2) this.best = 2;
      this.own = true;
      this.memory = Math.sin(1 + this.memory + this.done);
      this.values = this.values.map((x, i) => Math.abs(Math.cos(x + this.memory * i)));
      if (this.done % 10 === 0) this.b *= 2;
      return this.done >= this.limit || this.done >= 1000;
    }
    accelerate(_set: unknown, solve: () => void) { this.use(); this.solve = solve; }
    started() { this.use(); return this.before === 0; }
    go_on_as(id: number) { this.running(); this.id = id; }
    zones() { this.running(); return new Uint8Array(this.values.length).fill(1, 0, 1); }
    /** Two loads. The nodes then show ten times β. */
    evaluate(design: Float64Array, beta: number, stressed: boolean) {
      this.running();
      if (design.length !== this.values.length) throw error('bad-input', 'a design needs a density for each cell');
      compute(this.id, stepMs + (stressed ? meanMs : 0));
      this.solve();
      this.done = 10 * beta;
      return new Evaluated(
        Float64Array.of(beta, 2 * beta), [design.map((x) => -x), design.map((x) => -2 * x)], new Float64Array(design.length).fill(0.1),
        Float64Array.from(stressed ? [3 * beta, 4 * beta] : []), stressed ? [design.map((x) => 3 * x), design.map((x) => 4 * x)] : [],
      );
    }
    /** The part carries only the first load. It takes `finishedMs` and has the card solve once. */
    finished_stress() {
      this.running();
      const end = performance.now() + finishedMs;
      while (performance.now() < end);
      this.solve();
      return Float64Array.of(this.done / 2, NaN);
    }
    /** Every node has half of its density as its volume, every eighth of a cell is filled up to the level. */
    place_density(density: Float32Array, level: number) {
      this.running();
      if (density.length !== this.count) throw error('bad-input', 'a finished part needs a density for each node');
      compute(this.id);
      given.push(['place', level]);
      return new PlacedPart(density.map((x) => x / 2), new Float32Array(8 * this.values.length).fill(level));
    }
    load(number: number) {
      this.running();
      return new Float32Array(3 * this.count).fill(number + 1);
    }
    /** Nothing holds the part along x. */
    displace(load: number, force: Float32Array, inBalance: boolean) {
      this.running();
      compute(this.id);
      given.push(['displace', load]);
      return force[0] && !inBalance ? undefined : force.map((f) => 3 * f);
    }
    displace_roughly(load: number, force: Float32Array, tolerance: number) {
      this.running();
      compute(this.id);
      given.push(['displace', load]);
      return force[0] ? undefined : new RoughlyMoved(force.map((f) => 3 * f * (1 - tolerance)), force.map((f) => f * tolerance));
    }
    differentiate(load: number, weights: Float64Array, displacements: Float32Array, byDensity: Float32Array) {
      this.running();
      compute(this.id);
      given.push(['differentiate', load, weights, displacements, byDensity]);
      return new Float64Array(this.values.length).fill(7);
    }
    resume(id: number, limit: number) {
      this.running();
      if (!Number.isInteger(limit)) throw error('bad-input', 'whole number');
      this.id = id;
      this.limit = limit;
    }
    last() {
      this.use();
      return this.own ? this.iteration(this.done) : undefined;
    }
    private iteration(number: number) {
      return new OptimizationIteration(number, this.b, this.tolerance, this.mechanism ? number / 10 : undefined, this.light ? 1 / number : undefined, this.safe ? 1 / number : undefined);
    }
    kept() {
      this.running();
      const best = this.best;
      return best === undefined ? undefined : new KeptDesign(() => this.iteration(best), new Float64Array(this.count).fill(best), this.holds.slice());
    }
    show_kept() {
      this.running();
      this.showsBest = this.best !== undefined && this.best !== this.done;
      return this.showsBest ? this.iteration(this.best ?? 0) : undefined;
    }
    private get showing() { return this.showsBest ? (this.best ?? 0) : this.done; }
    converged() { this.running(); return this.done >= 1000; }
    /** Every ten iterations, near the material only */
    changed_cells() { this.running(); return this.isNear && this.done > 1 && this.done % 10 === 1; }
    /** Every node shows the number of the iteration. */
    show_density() {
      this.running();
      this.shown().fill(this.showing);
      return this.at;
    }
    mesh_density() { this.running(); if (noRoom) throw error('out-of-memory', 'not enough memory'); return this.withMesh ? new Float32Array(4).fill(this.showing) : undefined; }
    nodes() { this.running(); return this.count; }
    /** Nothing carries the load in the first iteration. */
    solid(level: number, load: number) {
      this.running();
      if (load > 1) return undefined;
      this.solve();
      if (noRoom) throw error('out-of-memory', 'not enough memory');
      if (unsolved) throw error('not-converged', 'no convergence within 1000 iterations');
      return this.done > 1 ? new SolidPart(new Float32Array(this.count).fill(this.showing), new Float32Array(3 * this.count).fill(-level - load), this.mechanism ? this.done / 20 : undefined, this.effects) : undefined;
    }
    design() { this.running(); return this.values.slice(); }
    iterations() { this.running(); return this.done; }
    beta() { this.running(); return this.b; }
    contact() { this.running(); return this.holds.slice(); }
    asymptotes() { this.running(); return new Float64Array(this.mechanism || this.light || this.safe ? 4 * this.values.length : 0).fill(this.done); }
    finished() { this.running(); return this.softer; }
    override free() {
      this.shown().fill(POISON);
      super.free();
    }
  }

  class PartFaces extends Tracked {
    constructor(private readonly count: number, private readonly angle: number) { super(); }
    of_triangle() { this.use(); return new Uint32Array(this.count); }
    areas() { this.use(); return new Float64Array([this.count, this.angle]); }
    edges() { this.use(); return new Uint32Array(); }
  }

  /** 1000 cells and the cell size as the only thin triangle. */
  class GridPlan extends Tracked {
    constructor(private readonly cell: number) { super(); }
    grid_cells() { this.use(); return new Float64Array([10, 20, 5]); }
    size() { this.use(); return new Float64Array([this.cell, this.cell, this.cell]); }
    origin() { this.use(); return new Float64Array([-1, -2, -3]); }
    cells() { this.use(); return 1000; }
    thin() { this.use(); return new Uint32Array([this.cell]); }
  }

  /** One triangle per byte of the file, and a mesh when the first byte is 9. */
  class OpenPart extends Tracked {
    constructor(private readonly count: number, private readonly withMesh: boolean) { super(); }
    faces(angle: number) {
      this.use();
      if (!(angle > 0 && angle <= 180)) throw error('bad-input', 'the angle must be above 0 and at most 180 degrees');
      return new PartFaces(this.count, angle);
    }
    plan(id: number, cell: number, chosen: Uint8Array, continuation: boolean) {
      this.use();
      given.push(['plan', cell, chosen, continuation]);
      compute(id);
      if (!(cell > 0)) throw error('bad-input', 'the cells need a positive size');
      return new GridPlan(cell);
    }
    plan_layer(id: number, cell: number, chosen: Uint8Array) {
      this.use();
      given.push(['plan_layer', cell, chosen]);
      compute(id);
      return new GridPlan(cell);
    }
    format() { this.use(); return 'stl'; }
    points() { return new Float64Array([0, 0, 0, 1, 0, 0, 0, 1, 0]); }
    triangles() { return Uint32Array.from({ length: 3 * this.count }, (_, i) => i % 3); }
    bounds() { return new Float64Array([0, 1, 2, 3, 4, 5]); }
    area() { return this.count; }
    volume() { return undefined; }
    bodies() { return 1; }
    unit() { return 'mm'; }
    dropped() { return 0; }
    turned() { return 0; }
    open_edges() { return new Uint32Array([0, 1]); }
    crowded_edges() { return new Uint32Array(); }
    twisted_edges() { return new Uint32Array(); }
    repair() { return undefined; }
    has_mesh() { this.use(); return this.withMesh; }
    mesh_points() { return new Float64Array(12); }
    mesh_cell_sizes() { return new Uint32Array([4]); }
    mesh_nodes() { return new Uint32Array([0, 1, 2, 3]); }
    node_of_point() { return new Uint32Array([2, 1, 0]); }
    cell_of_triangle() { return new Uint32Array(this.count); }
    mesh_used_nodes() { return 4; }
    mesh_volume() { return 6; }
    mesh_memory() { return 5000; }
    mesh_grid(around: OpenPart, layer: boolean) {
      around.use();
      return new GridPlan(around === this ? 0.5 : layer ? 0.125 : 0.25);
    }
    body_fitted(id: number, cell: number, angle: number, layer: boolean) {
      this.use();
      given.push(['fit', cell, angle, layer]);
      compute(id);
      if (!(cell > 0)) throw error('bad-input', 'the size of the cells must be positive');
      return new FittedPart(this.count);
    }
  }

  class FittedPart extends Tracked {
    constructor(private readonly count: number) { super(); }
    lies_on() { this.use(); return new Uint32Array(this.count).fill(7); }
    worst() { this.use(); return 0.75; }
    left_out() { this.use(); return 0.25; }
    take() { this.free(); return new OpenPart(this.count, true); }
  }

  /** Reads one byte per step. The byte 0 is an error, 254 an exception that passes through the core, 255 a trap. */
  class OpenFileJob extends Tracked {
    private read = 0;
    private readonly bytes: Uint8Array;
    constructor(private readonly id: number, _name: string, bytes: Uint8Array) {
      super();
      this.bytes = bytes.slice();
    }
    turn(...axes: number[]) {
      if (axes.includes(0)) throw error('bad-input', 'a turn names the axes 1 to 3 of the file');
      given.push(['turn', ...axes]);
    }
    step() {
      this.use();
      compute(this.id);
      const byte = this.bytes[this.read++];
      if (byte === 0) throw error('bad-input', 'this is no STL file');
      if (byte === 254) throw new RangeError('Maximum call stack size exceeded');
      if (byte === 255) throw new WebAssembly.RuntimeError('unreachable');
      return this.read >= this.bytes.length;
    }
    fraction() { return this.read / this.bytes.length; }
    take() { this.use(); return new OpenPart(this.bytes.length, this.bytes[0] === 9); }
  }

  const replaced = {
    GridProblem, PartProblem, OptimizationParameters, OptimizationIteration, OptimizationJob, OpenFileJob,
    version: () => 'stand-in',
    set_threads: (threads: number) => given.push(['threads', threads]),
    last_panic: () => 'trapped on purpose',
    cancel: (id: number) => {
      new Int32Array(memory.buffer, 0, 1)[0] = id;
    },
  };
  return {
    core: {
      api: { ...rest, ...replaced } as unknown as CoreApi,
      memory,
      build: shared ? 'threaded' : 'single',
      threads: 1,
      ...(mostThreads !== undefined && { mostThreads }),
      cancelWord: shared ? cancelWord : null,
      ...(cardMs !== undefined && {
        graphics: {
          name: 'stand-in',
          set: () => undefined,
          solve: () => { waited++; return undefined; },
          takeWaited: () => {
            const taken = { set: 0, solve: waited * cardMs, givenUp: cardGivesUp ? waited : 0 };
            waited = 0;
            return taken;
          },
        },
      }),
    },
    given,
    alive: () => [...live].map((o) => o.constructor.name),
  };
}
