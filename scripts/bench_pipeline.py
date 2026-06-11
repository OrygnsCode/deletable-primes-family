"""End-to-end pipeline rate probe: rebuild stored levels, count-only, timed.

Uses the frontier sets the gate run left on disk. Each probe re-derives a
published count (so it doubles as a mini-gate) and reports the effective
candidates/second through the full path: generation -> bucketing -> dedup ->
Miller-Rabin -> count.

    python scripts/bench_pipeline.py
"""
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.family_driver import FamilyBuilder

WORK = os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work")
PROBES = [(12, 9), (6, 13)]          # (base, level): small and medium rebuilds


def main():
    with open(os.path.join(PROJECT_ROOT, "data", "family_data.json")) as f:
        family = json.load(f)
    pub = {info["base"]: info["terms"] for info in family.values()}

    print(f"{'base':>4} {'lvl':>3} {'candidates':>13} {'time':>7} "
          f"{'rate':>10} verdict")
    for b, n in PROBES:
        builder = FamilyBuilder(b, work_dir=WORK)
        prev = builder.load_set(n - 1)
        cand = len(prev) * n * b
        t0 = time.perf_counter()
        count, _ = builder.build_level(n, prev, write_out=False)
        dt = time.perf_counter() - t0
        ok = "ok" if count == pub[b][n - 1] else "MISMATCH"
        print(f"{b:>4} {n:>3} {cand:>13,} {dt:>6.1f}s "
              f"{cand/dt/1e6:>7.0f}M/s {ok}")


if __name__ == "__main__":
    main()
