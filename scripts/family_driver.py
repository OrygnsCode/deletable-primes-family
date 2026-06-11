"""Production driver for the deletable-prime family (one base at a time).

Builds levels bottom-up. Level 1 = primes < b. Each later level is built in
value-range buckets: per bucket, the whole predecessor set streams through the
GPU generator, in-bucket candidates accumulate, are deduplicated (cp.unique),
primality-tested (the audited Miller-Rabin engine), counted, and (unless the
level is count-only) appended to the level's set file. Buckets are processed
in value order and cp.unique returns sorted values, so set files are strictly
increasing end to end: an invariant the tests check, and file_size/8 must
always equal the recorded count.

Safety:
- a bucket whose accumulated candidates would exceed the VRAM budget raises
  BucketOverflow; build_level retries the whole level with twice the buckets
  (a level is atomic, so a retry can never mix partial results),
- every completed level is checkpointed to a manifest (atomic replace);
  build_to resumes from the last level whose set file exists,
- a rolling window deletes the level n-2 file once level n is done
  (keep_all=True retains everything, for tests and small bases),
- all values must stay below 2^63 (the MR engine contract); asserted.

Set files are raw little-endian uint64 (.u64), named level_NN.u64.
"""
import json
import math
import os
import queue
import shutil
import threading

import numpy as np
import cupy as cp

from scripts.family_gen import (
    powers, bucket_edges, gen_candidates_in_range, gen_slabs,
)
from scripts.mr_gpu import gpu_is_prime_device

SMALL_PRIMES = (2, 3, 5, 7, 11)          # enough for bases up to 12
PREV_CACHE_CAP = 4 * (1 << 30)           # cache predecessor in VRAM up to 4 GB
AUTO_MRFIRST_CAND = 10 ** 9              # auto: bucketed collapses past ~1e9
                                         # candidates (measured 20x slower at
                                         # 4.5e9); mrfirst from here up
MAX_SPILL_FILES = 4096                   # OS handle headroom (Windows ~8k cap)


class BucketOverflow(Exception):
    pass


class FamilyBuilder:
    def __init__(self, base, work_dir=None, chunk_q=1 << 22,
                 bucket_budget_bytes=2_500_000_000, keep_all=False,
                 chunk_mr=1 << 24, batch_elems=1 << 26):
        if not 3 <= base <= 12:
            raise ValueError("base must be in 3..12")
        self.b = base
        self.chunk_q = chunk_q
        self.chunk_mr = chunk_mr          # mrfirst predecessor chunk (16M)
        self.batch_elems = batch_elems    # survivors buffered before a flush
                                          # (0.5 GB flushes: gentler I/O bursts
                                          # after the 2026-06-11 0xA bugcheck)
        self.budget = bucket_budget_bytes
        self.keep_all = keep_all
        self.pw = powers(base)
        root = work_dir or os.environ.get("DELETABLE_WORK") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")
        self.dir = os.path.join(root, f"base{base:02d}")
        os.makedirs(self.dir, exist_ok=True)

    # -- storage ---------------------------------------------------------
    def _set_path(self, n):
        return os.path.join(self.dir, f"level_{n:02d}.u64")

    def _manifest_path(self):
        return os.path.join(self.dir, "manifest.json")

    def _load_manifest(self):
        if os.path.exists(self._manifest_path()):
            with open(self._manifest_path()) as f:
                raw = json.load(f)
            return {int(k): v for k, v in raw["counts"].items()}
        return {}

    def _save_manifest(self, counts):
        tmp = self._manifest_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"base": self.b,
                       "counts": {str(k): v for k, v in counts.items()}}, f,
                      indent=1)
        os.replace(tmp, self._manifest_path())

    def _finalize_set(self, n, tmp, count):
        if os.path.getsize(tmp) != 8 * count:
            raise RuntimeError(f"level {n}: tmp size disagrees with count")
        os.replace(tmp, self._set_path(n))

    def load_set(self, n):
        """Sorted uint64 memmap of level n's set file."""
        return np.memmap(self._set_path(n), dtype=np.uint64, mode="r")

    # -- levels ----------------------------------------------------------
    def level1(self):
        return np.array([p for p in SMALL_PRIMES if p < self.b],
                        dtype=np.uint64)

    def build_level(self, n, prev, write_out=True, n_buckets=None,
                    max_retries=6, method="bucketed"):
        """Build level n from the sorted predecessor array/memmap `prev`.
        Returns (count, tmp_file_path or None if not write_out); the caller
        finalizes the tmp file. Retries with more buckets on overflow.

        method: "bucketed" re-streams the predecessor per value bucket and
        dedups before testing (the original verified path; predecessor is
        cached in VRAM when it fits). "mrfirst" reads the predecessor exactly
        once, primality-tests candidates immediately, and routes only the
        prime survivors into value-range spill files for dedup: the path that
        scales to predecessors far larger than VRAM. "auto" picks mrfirst for
        big levels. Both paths must produce identical sets (tests pin this).
        """
        if self.b ** n >= 1 << 63:
            raise ValueError(f"level {n} exceeds the 2^63 engine limit")
        c_est = max(1, len(prev) * n * self.b)
        if method == "auto":
            method = "mrfirst" if (c_est > AUTO_MRFIRST_CAND
                                   or len(prev) * 8 > PREV_CACHE_CAP) \
                else "bucketed"
        if method == "mrfirst":
            # spill holds prime survivors (~8% of candidates with duplicates);
            # size K2 so one spill file dedups within the VRAM budget. x8
            # margin: value skew made one file overflow a x4 margin in
            # production (base 5 level 24), wasting a whole retry attempt
            spill_est = max(1, int(c_est * 0.08))
            K = n_buckets or max(8, math.ceil(spill_est * 8 * 8 * 3 / self.budget))
            build = self._build_level_mrfirst
        else:
            K = n_buckets or max(1, math.ceil(c_est * 8 * 4 / self.budget))
            build = self._build_level_k
        for _ in range(max_retries):
            try:
                return build(n, prev, K, write_out)
            except BucketOverflow:
                K *= 2
        raise RuntimeError(f"level {n}: bucket overflow at K={K} ({method})")

    def _prev_chunks(self, prev, d_cache, chunk=None, prefetch=False):
        """Yield device uint64 chunks of the predecessor. With a VRAM cache,
        slices of the resident array; otherwise host reads per chunk, with an
        optional read-ahead thread so disk I/O overlaps GPU compute."""
        chunk = chunk or self.chunk_q
        if d_cache is not None:
            for s in range(0, int(d_cache.size), chunk):
                yield d_cache[s:s + chunk]
            return
        if not prefetch:
            for s in range(0, len(prev), chunk):
                yield cp.asarray(np.ascontiguousarray(prev[s:s + chunk]))
            return
        q = queue.Queue(maxsize=2)

        def reader():
            for s in range(0, len(prev), chunk):
                q.put(np.ascontiguousarray(prev[s:s + chunk]))
            q.put(None)

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        while True:
            host = q.get()
            if host is None:
                break
            yield cp.asarray(host)
        t.join()

    def _build_level_k(self, n, prev, K, write_out):
        """Build level n with K buckets. Buckets stream straight to the .tmp
        set file in value order (bounded memory at any level size); the file
        is renamed into place only if the whole level completes. When the
        predecessor fits PREV_CACHE_CAP it is uploaded to VRAM once instead of
        being re-read from disk for every bucket."""
        m = n - 1
        edges = bucket_edges(self.b, n, K)
        d_cache = cp.asarray(np.ascontiguousarray(prev)) \
            if len(prev) * 8 <= PREV_CACHE_CAP else None
        count = 0
        tmp = self._set_path(n) + ".tmp"
        sink = open(tmp, "wb") if write_out else None
        try:
            for k in range(K):
                lo, hi = edges[k], edges[k + 1]
                if lo == hi:
                    continue
                parts, total = [], 0
                for d_q in self._prev_chunks(prev, d_cache):
                    cand = gen_candidates_in_range(d_q, m, self.b, self.pw,
                                                   lo, hi)
                    if cand.size:
                        parts.append(cand)
                        total += int(cand.size)
                        if total * 8 * 3 > self.budget:
                            del parts, d_q, cand
                            cp.get_default_memory_pool().free_all_blocks()
                            raise BucketOverflow
                if not parts:
                    continue
                uniq = cp.unique(cp.concatenate(parts))
                del parts
                d_flags = cp.empty(uniq.size, dtype=cp.uint8)
                gpu_is_prime_device(uniq, d_flags)
                primes = uniq[d_flags.view(cp.bool_)]
                count += int(primes.size)
                if write_out and primes.size:
                    sink.write(cp.asnumpy(primes).tobytes())
                del uniq, d_flags, primes
                if d_cache is None:
                    cp.get_default_memory_pool().free_all_blocks()
        finally:
            if sink:
                sink.close()
        if not write_out:
            return count, None
        return count, tmp

    def _spill_edges(self, n, prev, K):
        """Spill-file boundaries at the QUANTILES of a sampled candidate
        distribution, so files fill evenly. Uniform edges overflow under the
        heavy value skew of insertion candidates (seen in production at base 5
        level 24 and base 3 level 35); quantile edges remove the skew at the
        source. Sampling ~128k predecessors costs well under a second."""
        m = n - 1
        lo, hi = self.b ** (n - 1), self.b ** n
        take = min(len(prev), 1 << 17)
        idx = np.linspace(0, len(prev) - 1, take, dtype=np.int64)
        d_q = cp.asarray(np.ascontiguousarray(np.asarray(prev)[idx]))
        sample = cp.sort(cp.concatenate(
            list(gen_slabs(d_q, m, self.b, self.pw))))
        cuts = [int(sample[int(i * sample.size / K)])
                for i in range(1, K)]
        del sample, d_q
        edges = [lo]
        for c in cuts:
            edges.append(min(max(c, edges[-1]), hi))
        edges.append(hi)
        return edges

    def _build_level_mrfirst(self, n, prev, K, write_out):
        """Build level n reading the predecessor exactly once. Candidates are
        primality-tested slab by slab as generated; the prime survivors
        (duplicates included) are routed by value range into K spill files.
        Each spill file is then deduplicated on the GPU in value order, so the
        final set file is strictly sorted exactly like the bucketed path's.
        Total disk traffic: predecessor once + survivors written and read
        once, instead of predecessor times K."""
        if K > MAX_SPILL_FILES:
            raise RuntimeError(
                f"level {n}: {K} spill files exceeds MAX_SPILL_FILES "
                f"({MAX_SPILL_FILES}); raise the bucket budget instead")
        m = n - 1
        edges = self._spill_edges(n, prev, K)
        d_edges = cp.asarray(np.array(edges[1:-1], dtype=np.uint64))
        spill_dir = os.path.join(self.dir, f"spill_{n:02d}")
        # purge stale spill files (from a killed run or a failed attempt):
        # mixing them with this attempt's files would corrupt the dedup
        if os.path.isdir(spill_dir):
            shutil.rmtree(spill_dir)
        os.makedirs(spill_dir)
        spaths = [os.path.join(spill_dir, f"s{k:05d}.u64") for k in range(K)]
        sinks = [open(p, "wb") for p in spaths]
        written = [0] * K
        cap = self.budget // 3                # per-file byte cap for dedup
        d_cache = cp.asarray(np.ascontiguousarray(prev)) \
            if len(prev) * 8 <= PREV_CACHE_CAP else None
        tmp = self._set_path(n) + ".tmp"
        count = 0

        # writer thread: spill-file writes overlap GPU compute. Items are
        # (file index, bytes); written[] accounting and the overflow check
        # stay in the main thread (sizes are known before enqueue).
        wq = queue.Queue(maxsize=2)       # small queue paces disk writes
        werr = []

        def writer():
            while True:
                item = wq.get()
                if item is None:
                    return
                k, payload = item
                try:
                    sinks[k].write(payload)
                except Exception as e:        # surfaced in the main thread
                    werr.append(e)
                    return

        wt = threading.Thread(target=writer, daemon=True)
        wt.start()

        parts, total = [], 0

        def flush():
            """One sort + one transfer + one filing pass for ~batch_elems
            survivors accumulated across many slabs."""
            nonlocal parts, total
            if not parts:
                return
            surv = cp.concatenate(parts) if len(parts) > 1 else parts[0]
            parts, total = [], 0
            surv = cp.sort(surv)
            cuts = cp.asnumpy(cp.searchsorted(surv, d_edges))
            host = cp.asnumpy(surv)
            del surv
            bounds = [0] + cuts.tolist() + [len(host)]
            for k in range(K):
                a, z = bounds[k], bounds[k + 1]
                if z > a:
                    written[k] += (z - a) * 8
                    if written[k] > cap:
                        raise BucketOverflow
                    wq.put((k, host[a:z].tobytes()))
            if werr:
                raise werr[0]

        try:
            for d_q in self._prev_chunks(prev, d_cache, chunk=self.chunk_mr,
                                         prefetch=True):
                for cand in gen_slabs(d_q, m, self.b, self.pw):
                    d_flags = cp.empty(cand.size, dtype=cp.uint8)
                    gpu_is_prime_device(cand, d_flags)
                    primes = cand[d_flags.view(cp.bool_)]
                    del d_flags
                    if primes.size:
                        parts.append(primes)
                        total += int(primes.size)
                        if total >= self.batch_elems:
                            flush()
            flush()
            wq.put(None)
            wt.join()
            if werr:
                raise werr[0]
            for s in sinks:
                s.close()
            sinks = []

            # dedup phase, with a read-ahead thread so the next spill file
            # loads from disk while the GPU dedups the current one
            sink_out = open(tmp, "wb") if write_out else None
            rq = queue.Queue(maxsize=2)

            def spill_reader():
                for k in range(K):
                    rq.put(np.fromfile(spaths[k], dtype=np.uint64)
                           if written[k] else None)
                rq.put(False)                 # end marker

            rt = threading.Thread(target=spill_reader, daemon=True)
            rt.start()
            try:
                while True:
                    seg = rq.get()
                    if seg is False:
                        break
                    if seg is None:
                        continue
                    uniq = cp.unique(cp.asarray(seg))
                    count += int(uniq.size)
                    if write_out and uniq.size:
                        sink_out.write(cp.asnumpy(uniq).tobytes())
                    del uniq
                rt.join()
            finally:
                if sink_out:
                    sink_out.close()
        finally:
            # drain pending writes so the sentinel always fits, then signal
            try:
                while True:
                    wq.get_nowait()
            except queue.Empty:
                pass
            wq.put(None)
            wt.join(timeout=60)
            for s in sinks:
                s.close()
            shutil.rmtree(spill_dir, ignore_errors=True)
            cp.get_default_memory_pool().free_all_blocks()
        if not write_out:
            return count, None
        return count, tmp

    def build_to(self, target_n, resume=False, final_count_only=True,
                 log=None, method="bucketed"):
        """Build levels 1..target_n. Returns {n: a(n)}. With resume=True,
        continues from the last checkpointed level whose set file exists."""
        counts = {}
        l1 = self.level1()
        start = 2
        prev = l1
        if resume:
            counts = self._load_manifest()
            done = [n for n in sorted(counts) if n >= 2
                    and os.path.exists(self._set_path(n))]
            if done:
                start = done[-1] + 1
                prev = self.load_set(done[-1])
        counts[1] = len(l1)
        for n in range(start, target_n + 1):
            write_out = (n < target_n) or not final_count_only
            count, tmp = self.build_level(n, prev, write_out=write_out,
                                          method=method)
            counts[n] = count
            if write_out:
                self._finalize_set(n, tmp, count)
            self._save_manifest(counts)
            if log:
                log(n, count)
            if not self.keep_all:
                old = self._set_path(n - 2)
                if os.path.exists(old):
                    os.remove(old)
            if write_out:
                prev = self.load_set(n)
        return counts
