import bracketUrl from '../../fixtures/geometry/bracket.stl?url';
import { EngineClient } from '../../interface/client';
import { PROFILE, type Profile } from '../src/graphics-profile';
import type { Iteration, JobSpec, OptimizeProgress } from '../../interface/protocol';
import { bracketPart } from '../test/support/bracket';

type Job = JobSpec<'optimize'> | JobSpec<'optimize-part'>;

interface Row {
  readonly part: string;
  readonly cubes: number;
  readonly solver: string;
  readonly median: number;
  readonly late: number;
  readonly waiting: { readonly set: number; readonly solve: number } | null;
  /** Systems that the card began and left to the processor, in the whole run. */
  readonly givenUp: number;
  readonly steps: number;
  readonly all: number;
  readonly deviation: number | null;
  readonly profile: Profile | null;
}

function element(id: string): HTMLElement {
  const found = document.getElementById(id);
  if (!found) throw new Error(`missing #${id}`);
  return found;
}
const say = (text: string) => { element('state').textContent = text; };

/** `fixtures/examples/beam_3d.json`; the sharpening starts early, so that the slow late iterations are among those measured. */
const beam = (across: number, maxIterations: number): JobSpec<'optimize'> => ({
  kind: 'optimize',
  grid: { cells: [across, 3 * across, across], size: [10 / across, 10 / across, 10 / across], origin: [0, 0, 0] },
  material: { young: 100, poisson: 0.25 },
  conditions: [
    { type: 'fixed', blocks: [{ min: [0, 0, 0], max: [1.49, 0, 10] }, { min: [8.51, 0, 0], max: [10, 0, 10] }], components: [true, true, true] },
    { type: 'load', blocks: [{ min: [4.5, 30, 4.5], max: [5.5, 30, 5.5] }], traction: [0, 0, -2] },
  ],
  parameters: {
    volumeFraction: 0.08, penalty: 3, epsilon: 1e-6, filterRadius: 0.6, moveLimit: 0.02, betaInterval: 10, betaMax: 128, maxIterations, tolerance: 1e-12,
  },
});

/** The angle bracket of the fixtures with every kind of condition, as the tests compute it, in a grid around it. */
async function bracket(engine: EngineClient, cellSize: number, maxIterations: number): Promise<JobSpec<'optimize-part'>> {
  const bytes = await (await fetch(bracketUrl)).arrayBuffer();
  const opened = (await engine.run({ kind: 'open-file', name: 'bracket.stl', bytes, angle: 30 })).result;
  const { grid } = (await engine.run({ kind: 'plan-grid', cellSize, symmetry: [] })).result;
  return bracketPart(opened, grid, cellSize, maxIterations);
}

const mean = (values: readonly number[]): number => values.reduce((a, b) => a + b, 0) / values.length;
const median = (values: readonly number[]): number => values.toSorted((a, b) => a - b)[Math.floor(values.length / 2)] ?? NaN;

/** Where the time goes on the card. */
function measureSteps(): Promise<Profile> {
  const channel = new BroadcastChannel(PROFILE);
  return new Promise<Profile>((resolve, reject) => {
    channel.onmessage = ({ data }: MessageEvent<Profile | { error: string }>) => {
      if ('error' in data) reject(new Error(data.error));
      else resolve(data);
    };
    channel.postMessage('measure');
  }).finally(() => { channel.close(); });
}

async function run(make: (engine: EngineClient) => Promise<Job>, graphics: boolean | 'software-too'): Promise<{ cubes: number; solver: string; iterations: Iteration[]; times: number[]; profile: Profile | null }> {
  const engine = new EngineClient(() => new Worker('/worker.js', { type: 'module' }), { graphics });
  const { capabilities } = await new Promise<{ capabilities: NonNullable<Extract<ReturnType<typeof engine.getStatus>, { state: 'ready' }>['capabilities']> }>((resolve, reject) => {
    const look = () => {
      const status = engine.getStatus();
      if (status.state === 'ready') resolve(status);
      if (status.state === 'failed') reject(new Error(status.message));
    };
    engine.subscribe(look);
    look();
  });
  const card = capabilities.graphics;
  if (card && 'error' in card) {
    engine.dispose();
    throw new Error(card.error);
  }
  const solver = card ? card.name : `${String(capabilities.threads)} threads`;
  const iterations: Iteration[] = [];
  const times: number[] = [];
  let before = 0;
  const onProgress = ({ iterations: fresh }: Pick<OptimizeProgress, 'iterations'>) => {
    const now = performance.now();
    for (const iteration of fresh) {
      iterations.push(iteration);
      times.push((now - before) / fresh.length);
    }
    if (fresh.length) before = now;
    say(`${solver}: iteration ${String(iterations.length)}`);
  };
  try {
    const spec = await make(engine);
    before = performance.now();
    const { result } = await engine.run(spec, { onProgress });
    // Without their times, which include the stress at the end.
    iterations.push(...result.iterations);
    if (card) say(`${solver}: measuring the steps on the card`);
    return { cubes: spec.grid.cells.reduce((a, b) => a * b, 1), solver, iterations, times, profile: card ? await measureSteps() : null };
  } finally {
    engine.dispose();
  }
}

const rows: Row[] = [];
const ms = (value: number): string => `${(value / 1000).toFixed(3)} s`;

function show(row: Row): void {
  rows.push(row);
  const { part, cubes, solver, median: middle, late, waiting, givenUp, steps, all, deviation, profile } = row;
  const line = document.createElement('tr');
  const cells = [
    part, cubes.toLocaleString('en'), solver, ms(middle), ms(late),
    waiting ? `${ms(waiting.solve)} solving, ${ms(waiting.set)} loading${givenUp ? `; it left ${String(givenUp)} systems to the processor` : ''}` : '', String(steps), ms(all), deviation === 0 ? 'none: the card failed, the processor took over' : (deviation?.toExponential(1) ?? ''),
  ];
  for (const text of cells) line.append(Object.assign(document.createElement('td'), { textContent: text }));
  element('rows').append(line);
  if (!profile) return;
  const sums = new Map<string, number>();
  for (const [name, time] of profile.steps) sums.set(name, (sums.get(name) ?? 0) + time);
  const sorted = [...sums].sort(([, a], [, b]) => b - a);
  const total = sorted.reduce((sum, [, time]) => sum + time, 0);
  element('profile').textContent = [
    `One step of the solver on the card, ${part}, ${cubes.toLocaleString('en')} cubes: ${total.toFixed(2)} ms. It copies ${profile.copyGBPerSecond.toFixed(1)} GB/s.`,
    ...sorted.map(([name, time]) => `${time.toFixed(3).padStart(9)} ms  ${name}`),
  ].join('\n');
}

async function compare(part: string, make: (engine: EngineClient) => Promise<Job>, softwareToo = false): Promise<void> {
  const buttons = [...document.querySelectorAll('button')];
  buttons.forEach((b) => { b.disabled = true; });
  try {
    let reference: Iteration[] | null = null;
    for (const graphics of [false, true]) {
      const { cubes, solver, iterations, times, profile } = await run(make, graphics && (softwareToo ? 'software-too' : true));
      const measured = times.slice(1); // without the setup
      const waits = iterations.slice(0, times.length).slice(-10).flatMap(({ graphics: g }) => (g ? [g] : []));
      show({
        profile, part, cubes, solver, median: median(measured), late: mean(measured.slice(-10)),
        waiting: waits.length ? { set: mean(waits.map((w) => w.set)), solve: mean(waits.map((w) => w.solve)) } : null,
        givenUp: iterations.reduce((sum, i) => sum + (i.graphics?.givenUp ?? 0), 0),
        steps: iterations.reduce((sum, i) => sum + i.solverIterations, 0), all: measured.reduce((a, b) => a + b, 0),
        deviation: reference && Math.max(...iterations.map(({ compliance }, i) => Math.abs(compliance / (reference?.[i]?.compliance ?? NaN) - 1))),
      });
      reference = iterations;
    }
    say('Done.');
  } catch (e) {
    say(`Stopped: ${e instanceof Error ? e.message : String(e)}`);
  } finally {
    buttons.forEach((b) => { b.disabled = false; });
  }
}

const jobs: readonly (readonly [name: string, part: string, make: (engine: EngineClient) => Promise<Job>])[] = [
  ...([[24, 40], [48, 40], [72, 30]] as const).map(([across, iterations]) => [`Beam, ${(3 * across ** 3).toLocaleString('en')} cubes`, 'beam', () => Promise.resolve(beam(across, iterations))] as const),
  ...([[1.25, 40], [0.8, 30]] as const).map(([cell, iterations]) => [`Bracket, cubes of ${String(cell)} mm`, 'bracket', (engine: EngineClient) => bracket(engine, cell, iterations)] as const),
];
for (const [name, part, make] of jobs) {
  const button = Object.assign(document.createElement('button'), { textContent: name });
  button.onclick = () => void compare(part, make);
  element('buttons').append(button);
}
element('copy').onclick = () => void navigator.clipboard.writeText(JSON.stringify({ browser: navigator.userAgent, rows }, null, 1));
Object.assign(window, { compare, rows, run, beam, bracket });
