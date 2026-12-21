# Asynchronous Parameter Server

A multithreaded parameter server in C++20 for asynchronous SGD. Worker threads stand in for the machines of a distributed training cluster: each one pulls a snapshot of the shared model, computes a gradient on its own slice of data, and pushes the update back. The server is the only component that modifies the weights.

The model is linear regression on synthetic data, so the learned weights can be checked against the true ones.

## How it works

```
worker loop (one thread per worker):
    snapshot = server.pull()          // copy of the current weights
    grad     = gradient(snapshot, my_batch)
    server.push(grad)                 // server applies w -= lr * grad
```

Two interchangeable server implementations:

- **`server`:** a `std::mutex` guards `pull` and `push`. The update loop is written so the compiler vectorizes it (SIMD).
- **`AtomicServer`:** lock-free. Each weight is updated with `std::atomic_ref<float>::fetch_sub` using `memory_order_relaxed`.

## Results

- Recovered every true weight of a synthetic 1,001-parameter model to within 0.005 (max absolute error).
- Scaled 9.6× from 1 to 16 worker threads on compute-heavy batches.
- Under high contention (101 parameters, 20-sample batches), the mutex reached **1.84M updates/sec** at 4 threads, **2× faster** than lock-free atomics.
- Mutex throughput fell 53% from 4 to 16 threads on a 10-core CPU, while atomics stayed flat and overtook the mutex by 8% once threads outnumbered cores.
- Verified race-free with ThreadSanitizer.

Full results, settings, and methodology: [benchmarks.md](benchmarks.md).

## Build and run

Requires GCC 11+ (or Clang) with C++20 support.

```
g++ -std=c++20 -Wall -O2 main.cpp -o ps && ./ps
```

Check for data races with ThreadSanitizer:

```
g++ -std=c++20 -Wall -O1 -g -fsanitize=thread main.cpp -o ps_tsan && ./ps_tsan
```

Settings such as worker count, rounds, features, and points per worker are constants at the top of `main`. To switch servers, change the server's type in `main`.