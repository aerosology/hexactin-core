//! Copies of arrays for JavaScript. The constructors of `js-sys` let the exception for a missing memory pass through
//! the running Rust code, which then keeps what it borrowed; here it becomes a `JobError`.

use crate::Failure;
use topo_core::job::JobError;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[derive(Clone)]
    #[wasm_bindgen(typescript_type = "Float32Array")]
    pub type Float32Array;
    #[wasm_bindgen(constructor, catch)]
    fn new(view: &js_sys::Float32Array) -> Result<Float32Array, JsValue>;

    #[derive(Clone)]
    #[wasm_bindgen(typescript_type = "Float64Array")]
    pub type Float64Array;
    #[wasm_bindgen(constructor, catch)]
    fn new(view: &js_sys::Float64Array) -> Result<Float64Array, JsValue>;

    #[wasm_bindgen(typescript_type = "Uint32Array")]
    pub type Uint32Array;
    #[wasm_bindgen(constructor, catch)]
    fn new(view: &js_sys::Uint32Array) -> Result<Uint32Array, JsValue>;

    #[wasm_bindgen(typescript_type = "Uint8Array<ArrayBuffer>")]
    pub type Uint8Array;
    #[wasm_bindgen(constructor, catch)]
    fn new(view: &js_sys::Uint8Array) -> Result<Uint8Array, JsValue>;
}

fn no_room<T>(values: &[T]) -> Failure {
    Failure(JobError::OutOfMemory {
        bytes: size_of_val(values),
    })
}

pub fn float32(values: &[f32]) -> Result<Float32Array, Failure> {
    // SAFETY: the view is copied at once; no Rust code runs in between that could move the memory.
    let view = unsafe { js_sys::Float32Array::view(values) };
    Float32Array::new(&view).map_err(|_| no_room(values))
}

pub fn float64(values: &[f64]) -> Result<Float64Array, Failure> {
    // SAFETY: as above.
    let view = unsafe { js_sys::Float64Array::view(values) };
    Float64Array::new(&view).map_err(|_| no_room(values))
}

pub fn uint32(values: &[u32]) -> Result<Uint32Array, Failure> {
    // SAFETY: as above.
    let view = unsafe { js_sys::Uint32Array::view(values) };
    Uint32Array::new(&view).map_err(|_| no_room(values))
}

pub fn uint8(values: &[u8]) -> Result<Uint8Array, Failure> {
    // SAFETY: as above.
    let view = unsafe { js_sys::Uint8Array::view(values) };
    Uint8Array::new(&view).map_err(|_| no_room(values))
}
