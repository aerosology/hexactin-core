use topo_core::discretization::{Grid, number, place};
use topo_core::job::{JobError, room_for, try_collect, try_vec};
use topo_core::symmetry::{Mirrored, Symmetry, Turn};

/// Goes on with what the nodes of a part have, layer by layer to the end of the whole grid: each node has the mean of its neighbors that are
/// known already.
pub(super) struct Around<'a> {
    grid: &'a Grid,
    symmetry: &'a Symmetry,
    /// All nodes, those of the part first and then layer by layer
    order: Vec<u32>,
    /// Of each node the layer around the part, from 1 on
    layers: Vec<u32>,
    /// So many of the `order` are at the part.
    at_part: usize,
}

fn neighbors(node: usize, count: [usize; 3]) -> impl Iterator<Item = usize> {
    let at = place(count, node);
    (0..6).filter_map(move |side| {
        let (d, up) = (side / 2, side % 2 == 1);
        let mut next = at;
        next[d] = if up { at[d] + 1 } else { at[d].checked_sub(1)? };
        (next[d] < count[d]).then(|| number(count, next))
    })
}

impl<'a> Around<'a> {
    /// `nodes`: of the share that is computed, those at the part
    pub fn new(grid: &'a Grid, symmetry: &'a Symmetry, nodes: &[u32]) -> Result<Self, JobError> {
        let count = grid.cells.map(|n| n + 1);
        let mut is_at = try_vec(false, symmetry.computed(grid.cells).map(|n| n + 1).iter().product())?;
        nodes.iter().for_each(|node| is_at[*node as usize] = true);
        let mut layers = try_vec(0, grid.node_count())?;
        let mut order = room_for(layers.len())?;
        for (node, layer) in layers.iter_mut().enumerate() {
            if is_at[symmetry.computed_node(grid.cells, node).0] {
                *layer = 1;
                order.push(node as u32);
            }
        }
        let at_part = order.len();
        let mut known = 0;
        while known < order.len() {
            let node = order[known] as usize;
            for next in neighbors(node, count) {
                if layers[next] == 0 {
                    layers[next] = layers[node] + 1;
                    order.push(next as u32);
                }
            }
            known += 1;
        }
        Ok(Self {
            grid,
            symmetry,
            order,
            layers,
            at_part,
        })
    }

    /// Of a movement of this kind, given for each node of the share
    pub fn movement(&self, share: &[[f64; 3]], kind: Mirrored) -> Result<Vec<[f32; 3]>, JobError> {
        let mirrored = |u, axis: usize| {
            let image = Turn::mirror(axis).vector(u);
            kind[axis].map_or(image, |like| like.of(image))
        };
        let whole = self.symmetry.unfold(self.grid, share, mirrored);
        self.go_on(try_collect(whole.map(|u| u.map(|x| x as f32)))?)
    }

    pub fn values(&self, share: &[f32]) -> Result<Vec<f32>, JobError> {
        let whole = self.symmetry.unfold(self.grid, share, |x, _| x);
        Ok(self.go_on(try_collect(whole.map(|x| [x]))?)?.into_flattened())
    }

    fn go_on<const N: usize>(&self, mut all: Vec<[f32; N]>) -> Result<Vec<[f32; N]>, JobError> {
        let count = self.grid.cells.map(|n| n + 1);
        for node in &self.order[self.at_part..] {
            let node = *node as usize;
            let mut sum = [0.0; N];
            let mut from = 0.0;
            for next in neighbors(node, count).filter(|next| self.layers[*next] + 1 == self.layers[node]) {
                sum.iter_mut().zip(&all[next]).for_each(|(sum, x)| *sum += x);
                from += 1.0;
            }
            all[node] = sum.map(|x| x / from);
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests;
