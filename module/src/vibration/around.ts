import type { GridSpec } from '../../../interface/protocol';

/** Gives the nodes around the `nodes` of the part what it has, layer by layer to the end of the grid, each the mean of its neighbors that are known already. `all`: one or more values for each node. */
export function aroundPart(all: Float32Array<ArrayBuffer>, nodes: Uint32Array, [nx, ny, nz]: GridSpec['cells']): Float32Array<ArrayBuffer> {
  const [row, layer] = [nx + 1, (nx + 1) * (ny + 1)];
  const count = layer * (nz + 1);
  const values = all.length / count;
  /** The nodes that are known, in the order in which they were found. */
  const found = new Uint32Array(count);
  found.set(nodes);
  /** Of each node the layer around the part, from 1 on; 0 is not known yet. */
  const layers = new Uint32Array(count);
  for (const node of nodes) layers[node] = 1;
  const visitNeighbors = (node: number, visit: (neighbor: number) => void) => {
    const [i, j, k] = [node % row, Math.floor(node / row) % (ny + 1), Math.floor(node / layer)];
    if (i > 0) visit(node - 1);
    if (i < nx) visit(node + 1);
    if (j > 0) visit(node - row);
    if (j < ny) visit(node + row);
    if (k > 0) visit(node - layer);
    if (k < nz) visit(node + layer);
  };
  let known = nodes.length;
  for (let at = 0; at < known; at++) {
    const node = found[at] ?? 0;
    const own = layers[node] ?? 0;
    if (own > 1) {
      let from = 0;
      visitNeighbors(node, (neighbor) => {
        if (layers[neighbor] !== own - 1) return;
        from++;
        for (let d = 0; d < values; d++) all[values * node + d] = (all[values * node + d] ?? 0) + (all[values * neighbor + d] ?? 0);
      });
      for (let d = 0; d < values; d++) all[values * node + d] = (all[values * node + d] ?? 0) / from;
    }
    visitNeighbors(node, (neighbor) => {
      if (layers[neighbor]) return;
      layers[neighbor] = own + 1;
      found[known++] = neighbor;
    });
  }
  return all;
}
