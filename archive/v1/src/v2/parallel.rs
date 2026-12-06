#![forbid(unsafe_code)]

//! Deterministic index-parallel helper behind the optional `parallel` feature.
//!
//! The API is identical with and without the feature: without it,
//! [`par_map_indexed`] is a plain serial map. With it, work is split into
//! contiguous index ranges executed by scoped `std::thread` workers. Each
//! worker returns its own indexed results, which are concatenated in worker
//! order; there is no shared scatter buffer and no scheduling-dependent
//! floating-point reduction. No external dependency and no `unsafe` are used.

/// Minimum number of items before the `parallel` feature starts worker threads.
///
/// Smaller inputs stay serial in both builds, avoiding thread overhead and
/// keeping behaviour identical for tiny problems.
pub const PARALLEL_MIN_ITEMS: usize = 64;

/// Minimum number of items assigned to one worker.
#[cfg(feature = "parallel")]
const MIN_ITEMS_PER_WORKER: usize = 32;

/// Blanket-implemented bound used by the `Triangulation` and `Mapping` traits.
///
/// Under `parallel` it proves that meshes and mappings can be shared with
/// scoped workers; without it every type still satisfies the bound, so the
/// public trait surface behaves exactly as before.
#[doc(hidden)]
#[cfg(feature = "parallel")]
pub trait ThreadSafe: Sync {}
#[cfg(feature = "parallel")]
impl<T: Sync + ?Sized> ThreadSafe for T {}

#[doc(hidden)]
#[cfg(not(feature = "parallel"))]
pub trait ThreadSafe {}
#[cfg(not(feature = "parallel"))]
impl<T: ?Sized> ThreadSafe for T {}

/// Closure bound that only requires `Sync` when threads are actually spawned.
#[doc(hidden)]
#[cfg(feature = "parallel")]
pub trait MapFn<R>: Fn(usize) -> R + Sync {}
#[cfg(feature = "parallel")]
impl<R, F> MapFn<R> for F where F: Fn(usize) -> R + Sync {}

#[doc(hidden)]
#[cfg(not(feature = "parallel"))]
pub trait MapFn<R>: Fn(usize) -> R {}
#[cfg(not(feature = "parallel"))]
impl<R, F> MapFn<R> for F where F: Fn(usize) -> R {}

/// Apply `f` to every index `0..n` and return the results in index order.
///
/// `f` must be pure and must not mutate shared state. With `parallel` enabled,
/// contiguous ranges are mapped by scoped threads; results are collected by
/// worker index, never written into a shared buffer. Without the feature the
/// same indices are visited serially.
pub fn par_map_indexed<R, F>(n: usize, f: F) -> Vec<R>
where
    R: Send,
    F: MapFn<R>,
{
    #[cfg(not(feature = "parallel"))]
    {
        (0..n).map(f).collect()
    }

    #[cfg(feature = "parallel")]
    {
        let available = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1);
        let workers = available.min(n.div_ceil(MIN_ITEMS_PER_WORKER));
        if n < PARALLEL_MIN_ITEMS || workers <= 1 {
            return (0..n).map(f).collect();
        }

        let chunk = n.div_ceil(workers);
        let chunks: Vec<Vec<R>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for worker in 0..workers {
                let start = worker * chunk;
                if start >= n {
                    break;
                }
                let end = (start + chunk).min(n);
                let map = &f;
                handles.push(
                    scope.spawn(move || (start..end).map(|index| map(index)).collect::<Vec<R>>()),
                );
            }
            handles
                .into_iter()
                .map(|handle| handle.join().expect("parallel worker panicked"))
                .collect()
        });
        chunks.into_iter().flatten().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_map_indexed_keeps_every_result_at_its_input_index() {
        let n = PARALLEL_MIN_ITEMS * 4;
        let results = par_map_indexed(n, |index| index * 3 + 1);
        assert_eq!(
            results,
            (0..n).map(|index| index * 3 + 1).collect::<Vec<_>>()
        );
        assert_eq!(par_map_indexed(0, |index| index), Vec::<usize>::new());
        assert_eq!(par_map_indexed(1, |index| index), vec![0]);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn par_map_indexed_uses_one_contiguous_range_per_worker() {
        if std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            <= 1
        {
            return;
        }
        let n = PARALLEL_MIN_ITEMS * 8;
        let observed = par_map_indexed(n, |index| (index, std::thread::current().id()));
        let indices: Vec<usize> = observed.iter().map(|(index, _)| *index).collect();
        assert_eq!(indices, (0..n).collect::<Vec<_>>());

        let mut ranges = std::collections::HashMap::new();
        for (index, thread) in observed {
            match ranges.entry(thread) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert((index, index));
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    let range = entry.get_mut();
                    assert_eq!(index, range.1 + 1, "worker indices must be contiguous");
                    range.1 = index;
                }
            }
        }
        assert!(ranges.len() > 1, "the threaded branch must spawn workers");
    }
}
