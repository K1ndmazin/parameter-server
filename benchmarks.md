Benchmarks

All numbers are pushes per second (one push = one gradient update applied by the server), reported as the median of 3 runs unless noted.

Environment
	
CPU	10 physical cores, 20 hardware threads (laptop)
OS	Linux (WSL)
Compiler	GCC 15, -std=c++20 -O2
Timing	std::chrono::steady_clock, started before the worker threads launch and stopped after all threads are joined. Data generation is excluded.
Throughput	pushes/sec = workers × rounds_per_worker / elapsed_seconds

Correctness was checked separately with ThreadSanitizer (-fsanitize=thread -O1 -g), with no data races reported for either server. Sanitizer builds were never used for timing.

Experiment 1: Scaling on compute-heavy batches

Question: how does throughput scale with worker threads when most of each push's time is spent computing the gradient?

Settings: 1,000 features (1,001 parameters), 3,000 points per worker, 1,000 rounds per worker (weak scaling: every worker does the same amount of work). Global mutex server, before the vectorization fix.

Workers	Pushes/sec	Speedup	Efficiency
1	487	1.0×	100%
2	964	2.0×	99%
4	1,700	3.5×	87%
8	2,904	6.0×	75%
16	4,698	9.6×	60%

Convergence: with 4 workers, the learned weights matched the true weights to a max absolute error (L∞) of about 0.005.

Notes:

The lock is held for microseconds per push, versus about 2 ms of gradient computation, so lock contention is not the limiting factor here.
Efficiency falls before the core count is reached. Likely causes: shared memory bandwidth (each worker streams a ~12 MB batch per gradient) and reduced clock speed with many cores active. Not yet verified.
Experiment 2: Mutex vs. lock-free atomics under high contention

Question: when workers spend a large share of their time at the server, which synchronization strategy is faster?

Settings: 100 features (101 parameters), 20 points per worker, 500,000 rounds per worker. Tiny batches make each gradient cheap, so pull and push dominate.

Strategies:

Mutex: std::mutex with std::lock_guard around pull and push.
Atomic: no lock; each weight is updated with std::atomic_ref<float>::fetch_sub and read with load, both memory_order_relaxed.
Results
Workers	Mutex (vectorized)	Atomic	Winner
4	1,840,000	932,000	Mutex, 2.0×
16	869,000	936,000	Atomic, 1.08×

Raw runs:

Mutex, 4 workers: 1.79M, 2.05M, 1.75M, 1.89M (4 runs)
Atomic, 4 workers: 932k, 949k, 907k
Mutex, 16 workers: 873k, 869k, 763k
Atomic, 16 workers: 905k, 967k, 936k
Findings
The mutex is 2× faster at 4 threads. A mutex push performs 2 atomic operations (lock and unlock) and then plain arithmetic. An atomic push performs 101 atomic read-modify-write operations, each a compare-and-swap loop for floats, and every worker writes every weight's cache line.
Retrograde scaling: mutex throughput fell 53% from 4 to 16 threads. Atomic throughput stayed flat.
Atomics win only under oversubscription (16 threads on 10 physical cores), by about 8%. Likely cause: lock-holder preemption. When the OS pauses a thread holding the mutex, every other worker blocks. A lock-free design has no lock holder to pause. Not yet isolated; a sweep of 8, 10, 12, and 14 workers would show whether the crossover lines up with the physical core count.
Preliminary sweep (100,000 rounds, before the vectorization fix)

The final comparison above uses 500,000 rounds. These earlier numbers are kept to show the trend: the mutex peaks at 4 workers, atomics peak at 8, and both decline after that.

Workers	Mutex	Atomic
1	585,000	354,000
2	924,000	549,000
4	1,473,000	755,000
8	1,213,000	1,012,000
16	594,000	715,000
Optimization: vectorizing the update loop

-fopt-info-vec-missed showed the mutex push loop was not vectorized. The loop read lr and the vectors' data through the server object, so the compiler could not rule out that writing a weight changes them (aliasing). Copying the learning rate, both data pointers, and the size into local variables before the loop fixed it; -fopt-info-vec then reported the loop as vectorized with 16-byte vectors.

Mutex, 4 workers, 500,000 rounds	Pushes/sec
Before (not vectorized)	1,660,000 (runs: 1.61M, 1.66M, 1.77M)
After (vectorized)	1,840,000
Gain	~10%

The ranges overlap slightly, so the exact percentage is approximate.

Methodology lessons
Early 10,000-round runs (under 0.2 s) suggested atomics were 1.5× faster than the mutex at 16 workers. Longer runs reversed this, so all final numbers use 500,000 rounds.
Benchmark runs should last at least about 0.5 s.
Compare strategies only at identical settings, including rounds per worker.
Max error is only comparable across rows when total data is held constant. In Experiment 2, low worker counts have fewer data points than parameters, so their max error is high. The experiment measures throughput only.