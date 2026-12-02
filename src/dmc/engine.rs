//! The seam between a dynamic run's schedule and the GPU: the propagator in
//! production, a gated fake in tests (I13).

use super::propagator::DynamicFrame;
use super::DynamicsError;
use std::future::Future;
use std::pin::Pin;

/// GPU work that reports when done. Polled with a no-op waker and never
/// blocked on, as browsers deliver GPU results only between frames.
pub(super) type Pending<T> = Pin<Box<dyn Future<Output = Result<T, DynamicsError>>>>;

pub(super) trait Engine {
    /// Moves of every copy one dispatch may hold, within GPU watchdogs.
    fn moves_per_dispatch(&self) -> u64;
    /// Submits one dispatch of the next `moves` moves of every copy (at
    /// most [`Self::moves_per_dispatch`]), resuming wherever the last one
    /// stopped, mid-sweep included; resolves once the GPU has run it.
    fn dispatch(&mut self, moves: u32) -> Pending<()>;
    /// Every copy's state after all work queued so far; at whole sweeps.
    fn read(&mut self) -> Pending<Vec<DynamicFrame>>;
    /// Lets finished work report itself, without waiting for any.
    fn poll(&self) -> Result<(), DynamicsError>;
    /// Blocks until queued work has run and reported itself; native only,
    /// as a browser must not block.
    #[cfg(not(target_arch = "wasm32"))]
    fn wait(&self) -> Result<(), DynamicsError>;
}
