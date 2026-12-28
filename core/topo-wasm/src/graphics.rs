//! The graphics card as the solver sees it: two functions of the module (`module/src/graphics.ts`), which get places in
//! the memory of the core and return when the card is done.

use js_sys::{Float64Array, Function};
use topo_core::accelerator::{Accelerator, Answer, System, Weights};
use wasm_bindgen::prelude::*;

pub struct Graphics {
    pub set: Function,
    pub solve: Function,
}

fn place(values: &[f32]) -> f64 {
    values.as_ptr() as usize as f64
}

impl Graphics {
    fn call(function: &Function, numbers: &[f64]) -> Option<Vec<f64>> {
        let result = function.call1(&JsValue::NULL, &Float64Array::from(numbers)).ok()?;
        Some(result.dyn_into::<Float64Array>().ok()?.to_vec())
    }
}

impl Accelerator for Graphics {
    fn set(&mut self, system: &System<'_>) -> bool {
        let (kind, weights) = match system.weights {
            Weights::None => (0, &[][..]),
            Weights::Shares(shares) => (1, shares),
            Weights::Stiffness(stiffness) => (2, stiffness),
        };
        let mut numbers = vec![
            system.size[0],
            system.size[1],
            system.size[2],
            system.poisson,
            system.epsilon,
            place(system.density),
            system.fixed.as_ptr() as usize as f64,
            place(system.direct),
            f64::from(kind),
            place(weights),
            system.sprung.len() as f64,
            system.sprung.as_ptr() as usize as f64,
            place(system.springs),
        ];
        for grid in &system.grids {
            numbers.extend(grid.cells.map(|n| n as f64));
            numbers.extend([grid.row as f64, grid.len as f64]);
            numbers.extend(grid.halved.map(|h| f64::from(u8::from(h))));
            numbers.extend([place(grid.matrix), place(grid.inverse)]);
            numbers.extend(grid.steps.as_flattened());
            numbers.push(f64::from(u8::from(grid.twice)));
        }
        Self::call(&self.set, &numbers).is_some()
    }

    fn solve(&mut self, r: &[Vec<f32>; 3], x: &mut [Vec<f32>; 3], goal: f64, reduction: f64) -> Option<Answer> {
        let [x0, x1, x2] = x.each_mut().map(|x| x.as_mut_ptr() as usize as f64);
        let numbers = [place(&r[0]), place(&r[1]), place(&r[2]), x0, x1, x2, goal, reduction];
        match Self::call(&self.solve, &numbers)?[..] {
            [length, iterations] => Some(Answer {
                length,
                iterations: iterations as usize,
            }),
            _ => None,
        }
    }
}
