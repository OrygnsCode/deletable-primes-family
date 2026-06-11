"""Microbenchmark: GPU Miller-Rabin throughput on candidate-like workloads.

Measures the kernel rate on device-resident batches of odd random u64 values
at the magnitudes the family climb will visit. Device-resident timing is the
honest production proxy: the pipeline generates candidates on the GPU, so no
host transfer sits in the hot path. The all-primes worst case is also measured
(every value runs all 7 witnesses).

    python scripts/bench_mr.py
"""
import os
import sys
import time

import numpy as np
import cupy as cp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.mr_gpu import gpu_is_prime_device

BATCH = 1 << 24                      # 16.8M candidates per launch
MAGNITUDES = [
    ("1e12 (early levels)", 10 ** 12),
    ("1e14 (mid levels)", 10 ** 14),
    ("1e16 (deep levels)", 10 ** 16),
    ("7e18 (deepest planned)", 7 * 10 ** 18),
]


def time_kernel(d_nums, d_out, repeats=3):
    gpu_is_prime_device(d_nums, d_out)            # warm-up / JIT
    cp.cuda.Stream.null.synchronize()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        gpu_is_prime_device(d_nums, d_out)
        cp.cuda.Stream.null.synchronize()
        best = min(best, time.perf_counter() - t0)
    return BATCH / best


def main():
    rng = np.random.default_rng(7)
    d_out = cp.zeros(BATCH, dtype=cp.uint8)
    print(f"batch {BATCH/1e6:.0f}M odd randoms, kernel-only, best of 3\n")
    rates = []
    for label, mag in MAGNITUDES:
        hi = min(mag * 5, (1 << 63) - 1)
        nums = rng.integers(mag, hi, size=BATCH, dtype=np.uint64) | 1
        d_nums = cp.asarray(nums)
        rate = time_kernel(d_nums, d_out)
        n_prime = int(d_out.sum())
        rates.append(rate)
        print(f"{label:<24} {rate/1e9:6.2f}e9 cand/s   "
              f"({n_prime/BATCH*100:.2f}% prime)")
        del d_nums

    # worst case: a batch that is entirely prime (all 7 witnesses run)
    base = 10 ** 15
    nums = rng.integers(base, base * 2, size=BATCH, dtype=np.uint64) | 1
    d_nums = cp.asarray(nums)
    gpu_is_prime_device(d_nums, d_out)
    primes = cp.asnumpy(d_nums)[cp.asnumpy(d_out).astype(bool)]
    reps = int(np.ceil(BATCH / len(primes)))
    all_primes = np.tile(primes, reps)[:BATCH]
    d_primes = cp.asarray(all_primes)
    rate_worst = time_kernel(d_primes, d_out)
    print(f"{'all-primes worst case':<24} {rate_worst/1e9:6.2f}e9 cand/s")

    slowest = min(rates)
    print(f"\nslowest realistic rate: {slowest/1e9:.2f}e9 cand/s")
    print(f"vs model assumptions:   conservative 0.1e9, mid 0.3e9")
    print(f"headroom over conservative model: {slowest/1e8:.0f}x")


if __name__ == "__main__":
    main()
