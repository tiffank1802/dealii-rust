#![forbid(unsafe_code)]

//! The [`Communicator`] boundary and an in-memory implementation for tests.
//!
//! [`Communicator`] is the only abstraction through which distributed
//! algorithms exchange data. It is deliberately minimal: rank and size
//! queries, a scalar sum reduction, an all-gather of variable-length `f64`
//! buffers, and a barrier. An MPI backend can implement the same trait behind
//! a feature flag later (`MPI_Comm_rank`, `MPI_Comm_size`, `MPI_Allreduce`,
//! `MPI_Allgatherv`, `MPI_Barrier`); no algorithm above it would change, and
//! no MPI dependency is needed today.
//!
//! [`MemoryWorld`] simulates `N` ranks in one process. Every rank is an
//! independent [`MemoryCommunicator`] object, and a shared registry drives
//! collectives: each rank deposits its contribution, the last arrival computes
//! the result in rank order, and every rank reads the same immutable result.
//! Reductions therefore have a deterministic order independent of thread
//! scheduling. A multi-rank collective waits for every rank, so run them
//! through [`MemoryWorld::run`], which executes the rank closures on scoped
//! threads. A single-rank communicator completes immediately and can be used
//! without `run`.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

use crate::{Result, error};

/// Message-passing interface used by distributed meshes and vectors.
///
/// Implementations must be cheap to clone: a clone refers to the same
/// communication context. Every collective must be called by all ranks in the
/// same order.
pub trait Communicator: Clone + Send + Sync {
    /// Zero-based rank of this process in the communicator.
    fn rank(&self) -> usize;

    /// Number of ranks in the communicator (at least one).
    fn size(&self) -> usize;

    /// Block until every rank has entered the barrier.
    fn barrier(&self);

    /// Sum `value` over all ranks and return the total on every rank.
    ///
    /// The memory implementation reduces in rank order, so the result is
    /// deterministic and independent of thread scheduling.
    fn sum(&self, value: f64) -> f64;

    /// Gather one buffer per rank, returned in rank order.
    ///
    /// Buffers may have different lengths (the `MPI_Allgatherv` analogue).
    fn all_gather(&self, value: &[f64]) -> Vec<Vec<f64>>;
}

/// A simulated world of `n_ranks` in-memory ranks.
///
/// All communicators created from the same world share one registry, which
/// matches collective calls across ranks. The world is thread-safe and can be
/// cloned cheaply; clones refer to the same registry.
#[derive(Debug, Clone)]
pub struct MemoryWorld {
    n_ranks: usize,
    shared: Arc<Shared>,
}

/// State shared by every rank of one [`MemoryWorld`].
#[derive(Debug)]
struct Shared {
    state: Mutex<WorldState>,
    condvar: Condvar,
}

/// One rendezvous queue per collective kind.
#[derive(Debug)]
struct WorldState {
    sum: Rendezvous<f64, f64>,
    gather: Rendezvous<Vec<f64>, Vec<Vec<f64>>>,
    barrier: Rendezvous<(), ()>,
}

/// A single collective call matched across ranks.
///
/// `slots` holds one contribution per rank. When the last rank arrives, the
/// contribution vector is reduced in rank order into the result type `R`, the
/// result is stored under the current `generation`, and every rank reads that
/// immutable result.
#[derive(Debug)]
struct Rendezvous<T, R> {
    generation: usize,
    arrived: usize,
    slots: Vec<Option<T>>,
    results: BTreeMap<usize, R>,
    /// Ranks that already read the current result; the last reader removes it.
    readers: usize,
}

impl<T, R> Rendezvous<T, R> {
    fn new(n_ranks: usize) -> Self {
        Self {
            generation: 0,
            arrived: 0,
            slots: (0..n_ranks).map(|_| None).collect(),
            results: BTreeMap::new(),
            readers: 0,
        }
    }
}

impl MemoryWorld {
    /// Create a world with `n_ranks` simulated ranks.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `n_ranks` is zero.
    pub fn new(n_ranks: usize) -> Result<Self> {
        if n_ranks == 0 {
            return Err(error("a communicator needs at least one rank"));
        }
        let shared = Shared {
            state: Mutex::new(WorldState {
                sum: Rendezvous::new(n_ranks),
                gather: Rendezvous::new(n_ranks),
                barrier: Rendezvous::new(n_ranks),
            }),
            condvar: Condvar::new(),
        };
        Ok(Self {
            n_ranks,
            shared: Arc::new(shared),
        })
    }

    /// Number of simulated ranks.
    pub fn n_ranks(&self) -> usize {
        self.n_ranks
    }

    /// Communicator of `rank`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `rank >= n_ranks`.
    pub fn communicator(&self, rank: usize) -> Result<MemoryCommunicator> {
        if rank >= self.n_ranks {
            return Err(error("rank out of bounds for the memory world"));
        }
        Ok(MemoryCommunicator {
            shared: Arc::clone(&self.shared),
            rank,
            size: self.n_ranks,
        })
    }

    /// Run `f` for every rank on its own scoped thread and collect the results
    /// in rank order.
    ///
    /// Collectives called inside `f` rendezvous across ranks. Panics propagate
    /// after every rank has joined; a rank that panics before a collective can
    /// leave the other ranks waiting, so keep assertions outside collective
    /// regions.
    pub fn run<R, F>(&self, f: F) -> Vec<R>
    where
        R: Send,
        F: Fn(usize, &MemoryCommunicator) -> R + Sync,
    {
        let communicators: Vec<MemoryCommunicator> = (0..self.n_ranks)
            .map(|rank| self.communicator(rank).expect("rank is in range"))
            .collect();
        std::thread::scope(|scope| {
            let handles: Vec<_> = communicators
                .iter()
                .map(|communicator| {
                    let f = &f;
                    scope.spawn(move || f(communicator.rank(), communicator))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("rank thread panicked"))
                .collect()
        })
    }
}

/// One rank of a [`MemoryWorld`].
///
/// The object is independent per rank: it stores only its rank, the world
/// size, and a shared handle to the world registry.
#[derive(Debug, Clone)]
pub struct MemoryCommunicator {
    shared: Arc<Shared>,
    rank: usize,
    size: usize,
}

impl MemoryCommunicator {
    /// Deposit one contribution, wait for every rank, and return the reduced
    /// result of this generation.
    ///
    /// `select` picks the rendezvous queue of the collective kind and
    /// `combine` reduces the rank-ordered contributions once all ranks arrived.
    fn rendezvous<T: Clone, R: Clone>(
        &self,
        value: T,
        select: impl Fn(&mut WorldState) -> &mut Rendezvous<T, R>,
        combine: impl FnOnce(Vec<T>) -> R,
    ) -> R {
        let mut state = self
            .shared
            .state
            .lock()
            .expect("memory world lock poisoned");
        let generation = {
            let rendezvous = select(&mut state);
            let generation = rendezvous.generation;
            rendezvous.slots[self.rank] = Some(value);
            rendezvous.arrived += 1;
            if rendezvous.arrived == self.size {
                let values: Vec<T> = rendezvous
                    .slots
                    .iter_mut()
                    .map(|slot| slot.take().expect("every rank contributed"))
                    .collect();
                let result = combine(values);
                rendezvous.results.insert(generation, result);
                rendezvous.generation += 1;
                rendezvous.arrived = 0;
                self.shared.condvar.notify_all();
            }
            generation
        };
        loop {
            {
                let rendezvous = select(&mut state);
                if let Some(result) = rendezvous.results.get(&generation) {
                    let result = result.clone();
                    rendezvous.readers += 1;
                    if rendezvous.readers == self.size {
                        // Every rank has seen this generation; keep the map
                        // bounded over long solver runs.
                        rendezvous.results.remove(&generation);
                        rendezvous.readers = 0;
                    }
                    return result;
                }
            }
            state = self
                .shared
                .condvar
                .wait(state)
                .expect("memory world lock poisoned");
        }
    }
}

impl Communicator for MemoryCommunicator {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    fn barrier(&self) {
        self.rendezvous((), |state| &mut state.barrier, |_| ());
    }

    fn sum(&self, value: f64) -> f64 {
        self.rendezvous(
            value,
            |state| &mut state.sum,
            |values| values.into_iter().fold(0.0, |total, value| total + value),
        )
    }

    fn all_gather(&self, value: &[f64]) -> Vec<Vec<f64>> {
        self.rendezvous(value.to_vec(), |state| &mut state.gather, |values| values)
    }
}
