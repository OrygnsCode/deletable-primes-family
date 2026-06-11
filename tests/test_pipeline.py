"""Audit of the family pipeline (generator + bucketed driver).

Ground truth is the sympy POC (poc_family.py), which was itself verified
against the published OEIS terms for all ten bases. The pipeline must
reproduce the POC's sets exactly (not just counts), through every code path:
bucketing, chunking, overflow retry, checkpoint/resume, rolling window,
count-only finals.

    python -m pytest tests/test_pipeline.py -v
"""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.poc_family import forward_level, to_digits, from_digits

try:
    import cupy as cp
    from scripts.family_gen import (powers, bucket_edges,
                                    gen_candidates_in_range)
    from scripts.family_driver import FamilyBuilder, BucketOverflow
    GPU = True
except (ImportError, OSError):
    GPU = False

pytestmark = pytest.mark.skipif(not GPU, reason="cupy not available")

SMALL_PRIMES = (2, 3, 5, 7, 11)


def poc_levels(b, depth_cap=500_000):
    """Ground-truth level sets via the POC's forward construction, as deep as
    is cheap. Returns {n: set}."""
    levels = {1: {p for p in SMALL_PRIMES if p < b}}
    n = 2
    while len(levels[n - 1]) * n * b <= depth_cap:
        levels[n] = forward_level(levels[n - 1], n, b)
        n += 1
    return levels


_POC_CACHE = {}


def poc(b):
    if b not in _POC_CACHE:
        _POC_CACHE[b] = poc_levels(b)
    return _POC_CACHE[b]


class TestBucketEdges:
    @pytest.mark.parametrize("b,n,K", [(3, 5, 1), (3, 5, 7), (10, 4, 16),
                                       (12, 3, 5), (7, 6, 3)])
    def test_exact_partition(self, b, n, K):
        e = bucket_edges(b, n, K)
        assert e[0] == b ** (n - 1) and e[-1] == b ** n
        assert all(e[i] <= e[i + 1] for i in range(K))
        # widths sum exactly to the range
        assert sum(e[i + 1] - e[i] for i in range(K)) == b ** n - b ** (n - 1)


class TestGeneration:
    @pytest.mark.parametrize("b", [3, 5, 7, 10, 12])
    def test_candidates_match_poc_insertions(self, b):
        lv = poc(b)
        n = max(k for k in lv if k >= 2)
        prev = sorted(lv[n - 1])
        # expected: every insertion of every Q, restricted to n-digit values
        expect = set()
        for q in prev:
            dq = to_digits(q, b)
            for pos in range(n):
                for d in range(b):
                    if pos == 0 and d == 0:
                        continue
                    expect.add(from_digits(dq[:pos] + [d] + dq[pos:], b))
        d_q = cp.asarray(np.array(prev, dtype=np.uint64))
        got = gen_candidates_in_range(d_q, n - 1, b, powers(b),
                                      b ** (n - 1), b ** n)
        got_host = set(cp.asnumpy(got).tolist())
        assert got_host == expect

    @pytest.mark.parametrize("b", [3, 6, 11])
    def test_in_range_count_invariant(self, b):
        # each Q contributes exactly n*b - 1 in-range candidates (with dups)
        lv = poc(b)
        n = max(k for k in lv if k >= 2)
        prev = np.array(sorted(lv[n - 1]), dtype=np.uint64)
        got = gen_candidates_in_range(cp.asarray(prev), n - 1, b, powers(b),
                                      b ** (n - 1), b ** n)
        assert int(got.size) == len(prev) * (n * b - 1)

    def test_bucket_union_equals_whole(self):
        b, K = 7, 5
        lv = poc(b)
        n = max(k for k in lv if k >= 2)
        prev = cp.asarray(np.array(sorted(lv[n - 1]), dtype=np.uint64))
        whole = cp.asnumpy(gen_candidates_in_range(
            prev, n - 1, b, powers(b), b ** (n - 1), b ** n))
        edges = bucket_edges(b, n, K)
        pieces = [cp.asnumpy(gen_candidates_in_range(
            prev, n - 1, b, powers(b), edges[k], edges[k + 1]))
            for k in range(K)]
        assert np.array_equal(np.sort(whole),
                              np.sort(np.concatenate(pieces)))


class TestDriverVsPOC:
    @pytest.mark.parametrize("b", list(range(3, 13)))
    def test_counts_and_sets(self, b, tmp_path):
        lv = poc(b)
        top = max(lv)
        fb = FamilyBuilder(b, work_dir=str(tmp_path), keep_all=True)
        counts = fb.build_to(top, final_count_only=False)
        for n in sorted(lv):
            assert counts[n] == len(lv[n]), \
                f"base {b} a({n}): {counts[n]} vs POC {len(lv[n])}"
            if n >= 2:
                got = np.array(fb.load_set(n))
                assert set(got.tolist()) == lv[n], f"base {b} level {n} set"
                assert np.all(got[1:] > got[:-1]), "set file not sorted"


class TestInvariances:
    def test_bucket_count_invariance(self, tmp_path):
        b = 5
        lv = poc(b)
        top = max(lv)
        results = []
        for K in (1, 3, 8):
            fb = FamilyBuilder(b, work_dir=str(tmp_path / f"k{K}"),
                               keep_all=True)
            prev = np.array(sorted(lv[top - 1]), dtype=np.uint64)
            count, tmp = fb.build_level(top, prev, write_out=True,
                                        n_buckets=K)
            data = np.fromfile(tmp, dtype=np.uint64)
            results.append((count, data.tobytes()))
        assert all(r == results[0] for r in results[1:])

    def test_chunk_size_invariance(self, tmp_path):
        b = 10
        lv = poc(b)
        top = max(lv)
        outs = []
        for cq in (1, 7, 1 << 20):
            fb = FamilyBuilder(b, work_dir=str(tmp_path / f"c{cq}"),
                               chunk_q=cq, keep_all=True)
            counts = fb.build_to(top, final_count_only=False)
            outs.append(tuple(counts[n] for n in sorted(counts)))
        assert outs[0] == outs[1] == outs[2]
        for n in sorted(lv):
            assert outs[0][n - 1] == len(lv[n])

    def test_cross_chunk_dedup(self, tmp_path):
        # 113 arises from 11 (insert 3 at the end) AND from 13 (insert 1 in
        # front); with chunk_q=1 those predecessors are in different chunks,
        # so the dedup must merge across chunks. POC sets are the truth.
        b = 10
        fb = FamilyBuilder(b, work_dir=str(tmp_path), chunk_q=1,
                           keep_all=True)
        counts = fb.build_to(3, final_count_only=False)
        lv = poc(b)
        assert counts[3] == len(lv[3])
        got = set(np.array(fb.load_set(3)).tolist())
        assert 113 in got and got == lv[3]


class TestOverflowRetry:
    def test_overflow_raises_and_retry_succeeds(self, tmp_path):
        b = 3
        lv = poc(b)
        top = max(lv)
        prev = np.array(sorted(lv[top - 1]), dtype=np.uint64)
        tiny = FamilyBuilder(b, work_dir=str(tmp_path / "tiny"),
                             bucket_budget_bytes=2000, keep_all=True)
        with pytest.raises(BucketOverflow):
            tiny._build_level_k(top, prev, 1, write_out=False)
        # an unsatisfiable budget must end in a hard error, never a wrong count
        with pytest.raises(RuntimeError):
            tiny.build_level(top, prev, write_out=False, max_retries=3)
        # a small-but-satisfiable budget must succeed via K escalation
        small = FamilyBuilder(b, work_dir=str(tmp_path / "small"),
                              bucket_budget_bytes=300_000, keep_all=True)
        count, _ = small.build_level(top, prev, write_out=False)
        assert count == len(lv[top])


class TestCheckpointResume:
    def test_resume_matches_fresh(self, tmp_path):
        b = 9
        lv = poc(b)
        top = max(lv)
        a = FamilyBuilder(b, work_dir=str(tmp_path / "a"), keep_all=True)
        fresh = a.build_to(top, final_count_only=False)
        c1 = FamilyBuilder(b, work_dir=str(tmp_path / "r"), keep_all=True)
        c1.build_to(top - 2, final_count_only=False)
        c2 = FamilyBuilder(b, work_dir=str(tmp_path / "r"), keep_all=True)
        resumed = c2.build_to(top, resume=True, final_count_only=False)
        assert resumed == fresh
        assert np.array_equal(np.array(c2.load_set(top)),
                              np.array(a.load_set(top)))

    def test_rolling_window(self, tmp_path):
        b = 8
        lv = poc(b)
        top = max(lv)
        fb = FamilyBuilder(b, work_dir=str(tmp_path), keep_all=False)
        counts = fb.build_to(top, final_count_only=False)
        files = sorted(f for f in os.listdir(fb.dir) if f.endswith(".u64"))
        assert len(files) <= 2, f"rolling window kept too much: {files}"
        for n in sorted(lv):
            assert counts[n] == len(lv[n])


class TestFinalCountOnly:
    def test_count_only_matches(self, tmp_path):
        b = 12
        lv = poc(b)
        top = max(lv)
        fa = FamilyBuilder(b, work_dir=str(tmp_path / "w"), keep_all=True)
        with_set = fa.build_to(top, final_count_only=False)
        fc = FamilyBuilder(b, work_dir=str(tmp_path / "c"), keep_all=True)
        count_only = fc.build_to(top, final_count_only=True)
        assert with_set == count_only
        assert not os.path.exists(fc._set_path(top))


class TestLevel1:
    @pytest.mark.parametrize("b,expect", [
        (3, [2]), (4, [2, 3]), (6, [2, 3, 5]), (8, [2, 3, 5, 7]),
        (12, [2, 3, 5, 7, 11]),
    ])
    def test_level1(self, b, expect, tmp_path):
        fb = FamilyBuilder(b, work_dir=str(tmp_path))
        assert fb.level1().tolist() == expect


class TestEngineLimit:
    def test_levels_beyond_2_63_refused(self, tmp_path):
        fb = FamilyBuilder(3, work_dir=str(tmp_path))
        with pytest.raises(ValueError):
            fb.build_level(41, np.array([5], dtype=np.uint64))
