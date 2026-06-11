"""Audit of the GPU Miller-Rabin kernel (the family pipeline's primality engine).

Ground truths: an independent numpy sieve (exhaustive small range) and sympy
(random and adversarial values). The kernel must agree everywhere; a primality
engine that is wrong even rarely silently corrupts every level built on it.

    python -m pytest tests/test_mr.py -v
"""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sympy import isprime

try:
    import cupy  # noqa: F401
    from scripts.mr_gpu import gpu_is_prime
    GPU = True
except (ImportError, OSError):
    GPU = False

pytestmark = pytest.mark.skipif(not GPU, reason="cupy not available")


def sieve(limit):
    """Independent ground truth: boolean primality array via numpy sieve."""
    is_p = np.ones(limit, dtype=bool)
    is_p[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if is_p[p]:
            is_p[p * p::p] = False
    return is_p


class TestExhaustiveSmall:
    def test_all_below_2e6(self):
        limit = 2_000_000
        truth = sieve(limit)
        nums = np.arange(limit, dtype=np.uint64)
        got = gpu_is_prime(nums)
        diff = np.nonzero(got != truth)[0]
        assert diff.size == 0, f"first disagreements at {diff[:10]}"


class TestRandomAcrossMagnitudes:
    @pytest.mark.parametrize("lo,hi", [
        (10 ** 6, 10 ** 9),
        (10 ** 9, 10 ** 12),
        (10 ** 12, 10 ** 15),
        (10 ** 15, 10 ** 18),
        (10 ** 18, (1 << 63) - 1),
    ])
    def test_vs_sympy(self, lo, hi):
        rng = np.random.default_rng(12345 + lo % 1000)
        nums = rng.integers(lo, hi, size=4000, dtype=np.uint64)
        got = gpu_is_prime(nums)
        for v, g in zip(nums.tolist(), got.tolist()):
            assert g == isprime(v), f"mismatch at {v}: gpu={g} sympy={isprime(v)}"


class TestAdversarial:
    def test_carmichael_numbers_are_composite(self):
        carmichaels = [561, 1105, 1729, 2465, 2821, 6601, 8911, 41041, 62745,
                       63973, 75361, 101101, 825265, 321197185, 5394826801,
                       232250619601, 9746347772161]
        got = gpu_is_prime(np.array(carmichaels, dtype=np.uint64))
        assert not got.any(), f"Carmichael passed: {np.array(carmichaels)[got]}"

    def test_base2_strong_pseudoprimes_are_composite(self):
        spsp2 = [2047, 3277, 4033, 4681, 8321, 15841, 29341, 42799, 49141,
                 52633, 65281, 74665, 80581, 85489, 88357, 90751,
                 3215031751, 3825123056546413051]
        got = gpu_is_prime(np.array(spsp2, dtype=np.uint64))
        assert not got.any(), f"spsp(2) passed: {np.array(spsp2)[got]}"

    def test_prime_squares_and_close_semiprimes(self):
        # squares and semiprimes are composite by construction; the largest,
        # 3037000493^2, sits just below the 2^63 engine limit
        ps = [10**9 + 7, 10**9 + 9, 2**31 - 1, 3037000493]
        vals = [p * p for p in ps] + [ps[0] * ps[1], ps[2] * ps[3]]
        assert max(vals) < (1 << 63), "fixture out of engine range"
        got = gpu_is_prime(np.array(vals, dtype=np.uint64))
        assert not got.any()

    def test_known_large_primes(self):
        vals = [2**61 - 1,                    # Mersenne prime
                (1 << 62) - 57, (1 << 63) - 25]
        for v in vals:
            assert isprime(v), "test fixture wrong"
        got = gpu_is_prime(np.array(vals, dtype=np.uint64))
        assert got.all()

    def test_family_magnitude_primes(self):
        # primes just below the deepest planned level values
        anchors = [3**39, 5**27, 4**22, 9**18, 12**12]
        vals, expect = [], []
        for a in anchors:
            for v in range(a - 200, a):
                vals.append(v)
                expect.append(isprime(v))
        got = gpu_is_prime(np.array(vals, dtype=np.uint64))
        assert got.tolist() == expect


class TestEdges:
    def test_tiny_and_even(self):
        nums = np.array([0, 1, 2, 3, 4, 5, 61, 62, 63, 67], dtype=np.uint64)
        got = gpu_is_prime(nums)
        assert got.tolist() == [False, False, True, True, False, True,
                                True, False, False, True]

    def test_limit_enforced(self):
        with pytest.raises(ValueError):
            gpu_is_prime(np.array([1 << 63], dtype=np.uint64))

    def test_empty(self):
        assert gpu_is_prime(np.array([], dtype=np.uint64)).size == 0
