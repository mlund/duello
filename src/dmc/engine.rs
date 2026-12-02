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
    /// Queues `sweeps` sweeps of every copy; resolves once the GPU has run them.
    fn advance(&mut self, sweeps: u32) -> Pending<()>;
    /// Every copy's state after all work queued so far.
    fn read(&mut self) -> Pending<Vec<DynamicFrame>>;
    /// Lets finished work report itself, without waiting for any.
    fn poll(&self) -> Result<(), DynamicsError>;
}
