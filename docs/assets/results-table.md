| Step | `pi05_libero` p50 / p99 | `pi05_droid` p50 / p99 | Speedup vs openpi (libero) |
|---|---|---|---|
| openpi (stock, JAX 0.5.3) | 52.70 / 53.08 ms | 52.36 / 52.78 ms | 1.00× |
| E0 parity engine | 43.15 / 43.37 ms | 43.15 / 43.39 ms | 1.22× |
| E2 skip empty camera | 34.23 / 34.67 ms | 34.20 / 34.53 ms | 1.54× |
| E3 prompt buckets | 30.50 / 30.90 ms | 31.21 / 32.05 ms | 1.73× |
| E9 precomputed adaRMS | 26.79 / 27.05 ms | 27.39 / 27.62 ms | 1.97× |
