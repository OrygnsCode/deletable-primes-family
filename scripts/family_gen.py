"""GPU candidate generation for the deletable-prime family pipeline.

Level n candidates are every value obtained by inserting one digit (base b)
into a level n-1 member. For a predecessor Q with m = n-1 digits, inserting
digit d at string position pos (0 = most significant) gives

    P = (Q div b^(m-pos)) * b^(m-pos+1) + d * b^(m-pos) + (Q mod b^(m-pos))

All arithmetic is element-wise uint64 cupy; every intermediate is < b^n < 2^63
so nothing can overflow. The (pos=0, d=0) insertion equals Q itself, which has
only m digits and therefore falls below the level range [b^(n-1), b^n); the
range filter removes it, so each Q contributes exactly n*b - 1 in-range
candidates (an invariant the tests assert).

Buckets: the level range is partitioned with integer arithmetic so the edges
cover it exactly regardless of divisibility; every candidate lands in exactly
one bucket.
"""
import numpy as np
import cupy as cp


def powers(b, limit=1 << 63):
    """[b^0, b^1, ...] as python ints, while < limit."""
    pw = [1]
    while pw[-1] * b < limit:
        pw.append(pw[-1] * b)
    return pw


def bucket_edges(b, n, n_buckets):
    """Integer edges partitioning [b^(n-1), b^n) into n_buckets sub-ranges.
    edges[0] = b^(n-1), edges[-1] = b^n, exactly, with no gaps or overlaps."""
    lo, hi = b ** (n - 1), b ** n
    span = hi - lo
    return [lo + (span * k) // n_buckets for k in range(n_buckets + 1)]


def gen_slabs(d_q, m, b, pw):
    """Yield one device array per (pos, digit) insertion: all candidates of
    that insertion for every predecessor in d_q. Skips only the degenerate
    (pos=0, d=0) insertion (equals Q itself). Every yielded candidate is a
    valid n-digit number, so no range filter is needed. Each slab has exactly
    d_q.size elements; used by the MR-first build path to keep peak memory at
    one slab instead of the full n*b expansion."""
    n = m + 1
    for pos in range(n):
        shift = np.uint64(pw[m - pos])
        shift_up = np.uint64(pw[m - pos + 1])
        low = d_q % shift
        high = d_q // shift
        baseval = high * shift_up + low
        for d in range(b):
            if pos == 0 and d == 0:
                continue
            yield baseval + np.uint64(d) * shift


def gen_candidates_in_range(d_q, m, b, pw, lo, hi):
    """All insertion candidates of the m-digit predecessors d_q (device uint64
    array) that land in [lo, hi). Returns a device uint64 array, duplicates
    included (dedup happens later, once per bucket)."""
    lo64, hi64 = np.uint64(lo), np.uint64(hi)
    parts = []
    n = m + 1
    for pos in range(n):
        shift = np.uint64(pw[m - pos])           # b^(m-pos)
        shift_up = np.uint64(pw[m - pos + 1])    # b^(m-pos+1)
        low = d_q % shift
        high = d_q // shift
        baseval = high * shift_up + low
        for d in range(b):
            if pos == 0 and d == 0:
                continue                          # equals Q; below range anyway
            cand = baseval + np.uint64(d) * shift
            sel = cand[(cand >= lo64) & (cand < hi64)]
            if sel.size:
                parts.append(sel)
    if not parts:
        return cp.empty(0, dtype=cp.uint64)
    return cp.concatenate(parts)
