"""Level 2 gates: reproduce EVERY published term of all ten family sequences.

For each base 3..12, the production pipeline (FamilyBuilder, the exact code
path the climb will use) builds from level 1 up to the published frontier with
all set files written, and every level's count is compared against the OEIS
data snapshot (data/family_data.json, fetched and saturation-checked
2026-06-10). Any mismatch fails that base; the campaign only proceeds if all
ten bases pass. Frontier sets remain on disk as the climb's starting points.

Work lives under work/ in the project (override with DELETABLE_WORK).

    python scripts/run_gates.py
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.family_driver import FamilyBuilder

WORK = os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work")


def main():
    with open(os.path.join(PROJECT_ROOT, "data", "family_data.json")) as f:
        family = json.load(f)

    results = {}
    all_pass = True
    run_t0 = time.perf_counter()
    print(f"work dir: {WORK}\n")
    for sid, info in sorted(family.items(), key=lambda kv: kv[1]["base"]):
        b, published = info["base"], info["terms"]
        frontier = info["n_max"]
        print(f"=== base {b} ({sid}): gate a(1)..a({frontier}) ===")
        builder = FamilyBuilder(b, work_dir=WORK)
        t0 = time.perf_counter()
        per_level = []

        def log(n, count, _pl=per_level, _pub=published):
            ok = (count == _pub[n - 1])
            _pl.append({"n": n, "count": count, "published": _pub[n - 1],
                        "ok": ok})
            mark = "ok" if ok else f"MISMATCH (published {_pub[n - 1]})"
            print(f"  n={n:>2}  {count:>12}  {mark}")
            sys.stdout.flush()

        counts = builder.build_to(frontier, resume=True,
                                  final_count_only=False, log=log)
        dt = time.perf_counter() - t0
        ok_all = all(counts.get(n) == published[n - 1]
                     for n in range(1, frontier + 1))
        all_pass = all_pass and ok_all
        verdict = "PASS" if ok_all else "FAIL"
        print(f"  base {b}: {verdict}  ({dt:.1f}s)\n")
        results[sid] = {"base": b, "frontier": frontier, "verdict": verdict,
                        "time_s": round(dt, 1),
                        "counts": {str(k): v for k, v in sorted(counts.items())}}

    total = time.perf_counter() - run_t0
    print(f"{'ALL GATES PASS' if all_pass else '*** GATE FAILURES ***'}"
          f"   (total {total:.1f}s)")

    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = {"purpose": "Level 2 gates: reproduce all published terms",
           "all_pass": all_pass, "total_time_s": round(total, 1),
           "work_dir": WORK, "results": results,
           "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    path = os.path.join(log_dir, f"gates_{ts}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"record: {path}")
    return 0 if all_pass else 2


if __name__ == "__main__":
    sys.exit(main())
