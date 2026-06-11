"""Audit of the MR-first build path (the scale architecture for big levels).

The bucketed path is pinned to the sympy POC by test_pipeline.py; this suite
pins MR-first to the bucketed path byte-for-byte, so both production engines
are anchored to the same ground truth while sharing no build logic beyond the
generator and the primality kernel.

    python -m pytest tests/test_mrfirst.py -v
"""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import cupy  # noqa: F401
    from scripts.family_driver import FamilyBuilder, BucketOverflow
    GPU = True
except (ImportError, OSError):
    GPU = False

pytestmark = pytest.mark.skipif(not GPU, reason="cupy not available")

DEPTHS = {3: 14, 5: 11, 7: 9, 10: 7, 12: 6}


def build(base, depth, work, method, **kw):
    b = FamilyBuilder(base, work_dir=str(work), keep_all=True, **kw)
    counts = b.build_to(depth, final_count_only=False, method=method)
    return b, counts


class TestMrfirstEqualsBucketed:
    @pytest.mark.parametrize("base", sorted(DEPTHS))
    def test_counts_and_set_bytes_identical(self, base, tmp_path):
        depth = DEPTHS[base]
        b1, c1 = build(base, depth, tmp_path / "bucketed", "bucketed")
        b2, c2 = build(base, depth, tmp_path / "mrfirst", "mrfirst")
        assert c1 == c2, f"base {base}: counts differ"
        for n in range(2, depth + 1):
            s1 = np.fromfile(b1._set_path(n), dtype=np.uint64)
            s2 = np.fromfile(b2._set_path(n), dtype=np.uint64)
            assert np.array_equal(s1, s2), f"base {base} level {n}: sets differ"
            assert len(s1) == c1[n]


class TestMrfirstInvariances:
    def _prev(self, tmp_path):
        b, counts = build(5, 10, tmp_path / "ref", "bucketed")
        return b, counts, b.load_set(9)

    def test_k_invariance(self, tmp_path):
        b, counts, prev = self._prev(tmp_path)
        ref = counts[10]
        for k in (1, 8, 64):
            got, _ = b.build_level(10, prev, write_out=False,
                                   n_buckets=k, method="mrfirst")
            assert got == ref, f"K={k}: {got} != {ref}"

    def test_chunk_invariance(self, tmp_path):
        b, counts, prev = self._prev(tmp_path)
        for cq in (1 << 8, 1 << 12, 1 << 22):
            b2 = FamilyBuilder(5, work_dir=str(tmp_path / f"c{cq}"),
                               keep_all=True, chunk_q=cq)
            got, _ = b2.build_level(10, prev, write_out=False,
                                    method="mrfirst")
            assert got == counts[10]

    def test_count_only_equals_with_set(self, tmp_path):
        b, counts, prev = self._prev(tmp_path)
        got, tmp = b.build_level(10, prev, write_out=True, method="mrfirst")
        b._finalize_set(10, tmp, got)
        assert got == counts[10]
        assert len(b.load_set(10)) == got

    def test_auto_dispatch_correct_count(self, tmp_path):
        b, counts, prev = self._prev(tmp_path)
        got, _ = b.build_level(10, prev, write_out=False, method="auto")
        assert got == counts[10]


class TestBatchedFlush:
    def _prev(self, tmp_path):
        b, counts = build(5, 10, tmp_path / "ref", "bucketed")
        return b, counts, b.load_set(9)

    def test_many_tiny_flushes_match(self, tmp_path):
        # batch_elems=512 forces hundreds of flushes through the writer
        # thread; the result must be identical to one big flush
        ref, counts, prev = self._prev(tmp_path)
        b = FamilyBuilder(5, work_dir=str(tmp_path / "tinybatch"),
                          keep_all=True, batch_elems=512)
        got, tmp = b.build_level(10, prev, write_out=True, method="mrfirst")
        b._finalize_set(10, tmp, got)
        assert got == counts[10]
        s_ref = np.fromfile(ref._set_path(10), dtype=np.uint64)
        s_got = np.fromfile(b._set_path(10), dtype=np.uint64)
        assert np.array_equal(s_ref, s_got)

    def test_chunk_mr_invariance(self, tmp_path):
        _, counts, prev = self._prev(tmp_path)
        for cm in (1 << 8, 1 << 14, 1 << 24):
            b = FamilyBuilder(5, work_dir=str(tmp_path / f"cm{cm}"),
                              keep_all=True, chunk_mr=cm)
            got, _ = b.build_level(10, prev, write_out=False,
                                   method="mrfirst")
            assert got == counts[10], f"chunk_mr={cm}"

    def test_flush_boundary_with_prefetch_path(self, tmp_path):
        # force the no-cache prefetch reader by shrinking the cache via a
        # large synthetic threshold bypass: use chunk_mr smaller than prev so
        # multiple prefetched chunks flow through the queue
        _, counts, prev = self._prev(tmp_path)
        b = FamilyBuilder(5, work_dir=str(tmp_path / "pf"),
                          keep_all=True, chunk_mr=64, batch_elems=2048)
        got, _ = b.build_level(10, prev, write_out=False, method="mrfirst")
        assert got == counts[10]


class TestStaleSpillDir:
    def test_stale_spill_files_are_purged(self, tmp_path):
        # a killed run leaves spill files behind (it never runs cleanup); a
        # later attempt must purge them, not mix them into its dedup. This
        # reproduces the production crash from 2026-06-11 (WinError 145 /
        # corrupted counts from inherited strays).
        ref, counts = build(5, 10, tmp_path / "ref", "bucketed")
        prev = ref.load_set(9)
        b = FamilyBuilder(5, work_dir=str(tmp_path / "stale"), keep_all=True)
        spill = os.path.join(b.dir, "spill_10")
        os.makedirs(spill)
        stray = np.arange(1000, dtype=np.uint64) * 2 + 5 ** 9  # junk values
        stray.tofile(os.path.join(spill, "s99999.u64"))
        got, _ = b.build_level(10, prev, write_out=False, method="mrfirst")
        assert got == counts[10], "stale spill data leaked into the count"
        assert not os.path.isdir(spill), "spill dir not cleaned up"


class TestMrfirstOverflow:
    def test_tiny_budget_escalates_or_errors(self, tmp_path):
        b, counts, prev = self._make(tmp_path)
        # satisfiable small budget: must succeed via K escalation
        small = FamilyBuilder(5, work_dir=str(tmp_path / "small"),
                              keep_all=True, bucket_budget_bytes=300_000)
        got, _ = small.build_level(10, prev, write_out=False, method="mrfirst")
        assert got == counts[10]
        # unsatisfiable: hard error, never a wrong count
        tiny = FamilyBuilder(5, work_dir=str(tmp_path / "tiny"),
                             keep_all=True, bucket_budget_bytes=24)
        with pytest.raises((RuntimeError, BucketOverflow)):
            tiny.build_level(10, prev, write_out=False, method="mrfirst",
                             max_retries=3)

    def _make(self, tmp_path):
        b, counts = build(5, 10, tmp_path / "ref", "bucketed")
        return b, counts, b.load_set(9)
