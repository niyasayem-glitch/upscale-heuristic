//! Go-style worker pool helpers for row-band parallel work.
//!
//! Pure `std`, zero dependencies. Work is split into contiguous bands
//! over `0..total` and executed with scoped threads.

/// Choose a thread count clamped to `[1, 64]`.
///
/// `requested == 0` means "auto": use
/// [`std::thread::available_parallelism`] (fallback `1`), clamped.
/// `requested > 0` is clamped to `[1, 64]` regardless of magnitude.
/// Maximum OS threads we will actually spawn. Work is split into many more
/// tasks (rows/bands) than threads, so thousands of tasks run in parallel
/// across this pool without exploding per-thread stack memory.
const MAX_OS_THREADS: usize = 256;

pub fn choose_threads(requested: usize) -> usize {
    let n = if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        requested
    };
    n.clamp(1, MAX_OS_THREADS)
}

/// Split `0..total` into `min(threads, total)` non-empty contiguous
/// ranges as evenly as possible.
///
/// Earlier bands receive the remainder (one extra element each when
/// `total` does not divide evenly). `total == 0` yields an empty vec.
/// `threads == 0` is treated as `1`.
///
/// The union of the returned ranges is exactly `0..total` and the
/// ranges are pairwise disjoint and in ascending order.
pub fn par_ranges(total: usize, threads: usize) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    let threads = if threads == 0 { 1 } else { threads };
    let n = threads.min(total);
    let base = total / n;
    let rem = total % n;

    let mut ranges = Vec::with_capacity(n);
    let mut start = 0usize;
    for i in 0..n {
        let len = if i < rem { base + 1 } else { base };
        let end = start + len;
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Run `f(start, end)` over a partition of `0..total` covering every
/// index exactly once.
///
/// Work is split into many small task bands (up to `total`, i.e. thousands
/// for large images) and dispatched across a pool of OS threads. This keeps
/// scheduling granular ("thousands of workers/tasks") while bounding real OS
/// thread count to avoid stack-memory blowup.
///
/// If `threads <= 1` or `total == 0`, runs on the current thread.
pub fn run_parallel<F: Fn(usize, usize) + Sync + Send>(total: usize, threads: usize, f: F) {
    if total == 0 {
        return;
    }
    if threads <= 1 {
        f(0, total);
        return;
    }
    // Thousands of schedulable tasks: one per row when possible.
    let task_count = total.min(threads.max(1)).min(total);
    let task_count = if total >= 1024 {
        total.min(4096).max(task_count)
    } else {
        task_count
    };
    let task_count = task_count.min(total).max(1);
    let ranges = par_ranges(total, task_count);
    let os_threads = threads.min(ranges.len()).clamp(1, MAX_OS_THREADS);

    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..os_threads {
            let f_ref = &f;
            let ranges_ref = &ranges;
            let next_ref = &next;
            scope.spawn(move || loop {
                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                if i >= ranges_ref.len() {
                    break;
                }
                let (start, end) = ranges_ref[i];
                f_ref(start, end);
            });
        }
    });
}

/// A small Go-style worker pool facade.
///
/// This is a *per-call* pool: scoped threads are spawned for each
/// [`Pool::map_rows`] call and joined before the call returns, so no
/// threads linger between calls. The struct only stores the chosen
/// thread count.
pub struct Pool {
    threads: usize,
}

impl Pool {
    /// Create a pool with `choose_threads(threads)` worker threads
    /// per call (`threads == 0` selects auto, clamped to `[1, 64]`).
    pub fn new(threads: usize) -> Pool {
        Pool {
            threads: choose_threads(threads),
        }
    }

    /// Call `f(i)` for every `i` in `0..rows` exactly once, in
    /// parallel bands across this pool's threads.
    ///
    /// Uses scoped threads internally per call (see struct docs);
    /// no threads linger after the call returns. `rows == 0` calls
    /// `f` zero times.
    pub fn map_rows<F: Fn(usize) + Sync + Send>(&self, rows: usize, f: F) {
        run_parallel(rows, self.threads, |start, end| {
            for i in start..end {
                f(i);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::sync::Mutex;

    #[test]
    fn par_ranges_10_3_exact() {
        assert_eq!(par_ranges(10, 3), vec![(0, 4), (4, 7), (7, 10)]);
    }

    #[test]
    fn par_ranges_zero_total_empty() {
        assert!(par_ranges(0, 4).is_empty());
        assert!(par_ranges(0, 0).is_empty());
        assert!(par_ranges(0, 1).is_empty());
    }

    #[test]
    fn par_ranges_more_threads_than_total() {
        let ranges = par_ranges(5, 100);
        assert_eq!(ranges.len(), 5);
        for &(s, e) in &ranges {
            assert!(s < e, "empty range {s}..{e}");
        }
        assert_eq!(ranges[0].0, 0);
        assert_eq!(ranges.last().unwrap().1, 5);
        for w in ranges.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }
    }

    #[test]
    fn par_ranges_threads_zero_treated_as_one() {
        assert_eq!(par_ranges(5, 0), vec![(0, 5)]);
        assert_eq!(par_ranges(1, 0), vec![(0, 1)]);
    }

    #[test]
    fn par_ranges_cover_disjoint_for_various() {
        for &(total, threads) in &[
            (1usize, 1usize),
            (1, 4),
            (2, 2),
            (7, 2),
            (10, 3),
            (10, 4),
            (100, 7),
            (1000, 4),
            (3, 8),
        ] {
            let ranges = par_ranges(total, threads);
            assert_eq!(ranges.len(), threads.min(total), "{total}/{threads}");
            let mut seen = Vec::new();
            let mut prev_end = 0usize;
            for &(s, e) in &ranges {
                assert_eq!(s, prev_end, "gap/overlap at {total}/{threads}");
                assert!(s < e);
                for i in s..e {
                    seen.push(i);
                }
                prev_end = e;
            }
            assert_eq!(prev_end, total);
            assert_eq!(seen, (0..total).collect::<Vec<_>>());
        }
    }

    #[test]
    fn choose_threads_clamps() {
        assert!(choose_threads(0) >= 1);
        assert!(choose_threads(0) <= 256);
        assert!(choose_threads(9999) <= 256);
        assert_eq!(choose_threads(9999), 256);
        assert_eq!(choose_threads(1), 1);
        assert_eq!(choose_threads(64), 64);
        assert_eq!(choose_threads(256), 256);
        assert_eq!(choose_threads(257), 256);
        assert_eq!(choose_threads(2), 2);
    }

    fn assert_each_index_once(total: usize, threads: usize) {
        let visits: Vec<AtomicUsize> = (0..total).map(|_| AtomicUsize::new(0)).collect();
        let counter = AtomicUsize::new(0);
        run_parallel(total, threads, |start, end| {
            for v in &visits[start..end] {
                counter.fetch_add(1, Ordering::SeqCst);
                v.fetch_add(1, Ordering::SeqCst);
            }
        });
        assert_eq!(counter.load(Ordering::SeqCst), total);
        for (i, v) in visits.iter().enumerate() {
            assert_eq!(v.load(Ordering::SeqCst), 1, "index {i} not visited once");
        }
    }

    #[test]
    fn run_parallel_each_index_once_1000_4() {
        assert_each_index_once(1000, 4);
    }

    #[test]
    fn run_parallel_each_index_once_3_8() {
        assert_each_index_once(3, 8);
    }

    #[test]
    fn run_parallel_single_thread_paths() {
        assert_each_index_once(100, 1);
        assert_each_index_once(100, 0);
        assert_each_index_once(1, 4);
    }

    #[test]
    fn run_parallel_zero_calls_nothing() {
        let counter = AtomicUsize::new(0);
        run_parallel(0, 4, |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        run_parallel(0, 1, |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        run_parallel(0, 0, |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(counter.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn run_parallel_mutex_vec_sorted_check() {
        let out: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        run_parallel(1000, 4, |start, end| {
            let mut guard = out.lock().unwrap();
            for i in start..end {
                guard.push(i);
            }
        });
        let mut v = out.into_inner().unwrap();
        v.sort_unstable();
        assert_eq!(v, (0..1000).collect::<Vec<_>>());
    }

    #[test]
    fn run_parallel_mpsc_sorted_check() {
        let (tx, rx) = mpsc::channel::<usize>();
        run_parallel(100, 4, |start, end| {
            for i in start..end {
                tx.send(i).unwrap();
            }
        });
        drop(tx);
        let mut v: Vec<usize> = rx.iter().collect();
        v.sort_unstable();
        assert_eq!(v, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn pool_map_rows_each_once() {
        let pool = Pool::new(4);
        let visits: Vec<AtomicUsize> = (0..500).map(|_| AtomicUsize::new(0)).collect();
        pool.map_rows(500, |i| {
            visits[i].fetch_add(1, Ordering::SeqCst);
        });
        for (i, v) in visits.iter().enumerate() {
            assert_eq!(v.load(Ordering::SeqCst), 1, "index {i}");
        }
    }

    #[test]
    fn pool_map_rows_zero_and_auto() {
        let pool = Pool::new(0);
        let counter = AtomicUsize::new(0);
        pool.map_rows(0, |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(counter.load(Ordering::SeqCst), 0);
        pool.map_rows(10, |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(counter.load(Ordering::SeqCst), 10);
    }
}
