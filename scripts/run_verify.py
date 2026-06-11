"""Level 3.5: independent re-derivation of every banked term, all ten bases.

Each base is re-climbed from level 1 to its sweep frontier in a FRESH work
directory (no file from the primary run is read), with perturbed execution:
different bucket budget (hence different spill-file counts and caps), smaller
predecessor chunks, smaller flush batches. Small levels route through the
bucketed engine (cross-engine vs the sweep's mrfirst); large levels run
mrfirst with the perturbed layout. Every level's count must match the primary
manifest, and published levels must match OEIS. Any mismatch fails the base.

    python scripts/run_verify.py
"""
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.family_driver import FamilyBuilder

PRIMARY = os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work")
VERIFY = PRIMARY + "_verify"


def main():
    with open(os.path.join(PROJECT_ROOT, "data", "family_data.json")) as f:
        family = json.load(f)

    all_ok = True
    results = {}
    run_t0 = time.perf_counter()
    for sid, info in sorted(family.items(), key=lambda kv: kv[1]["base"]):
        b, published = info["base"], info["terms"]
        with open(os.path.join(PRIMARY, f"base{b:02d}", "manifest.json")) as f:
            banked = {int(k): v for k, v in json.load(f)["counts"].items()}
        target = max(banked)
        print(f"=== base {b}: re-derive a(1)..a({target}) "
              f"({target - len(published)} new terms) ===")
        builder = FamilyBuilder(
            b, work_dir=VERIFY,
            bucket_budget_bytes=1_500_000_000,   # different K and file caps
            chunk_q=1 << 21, chunk_mr=1 << 23,   # different chunking
            batch_elems=1 << 25,                 # different flush cadence
        )
        t0 = time.perf_counter()
        mism = []

        def log(n, count, _b=banked, _p=published, _m=mism):
            ref = _b.get(n)
            pub = _p[n - 1] if n <= len(_p) else None
            ok = (count == ref) and (pub is None or count == pub)
            if not ok:
                _m.append(n)
            tag = "ok" if ok else f"MISMATCH (banked {ref}, published {pub})"
            print(f"  a({n}) = {count}  {tag}")
            sys.stdout.flush()

        counts = builder.build_to(target, final_count_only=True,
                                  method="auto", log=log, resume=True)
        dt = time.perf_counter() - t0
        ok_all = not mism and all(
            counts.get(n) == banked.get(n) for n in range(2, target + 1))
        all_ok = all_ok and ok_all
        print(f"  base {b}: {'VERIFIED' if ok_all else 'FAILED'}  ({dt:.0f}s)\n")
        results[sid] = {"base": b, "target": target,
                        "verdict": "VERIFIED" if ok_all else "FAILED",
                        "time_s": round(dt, 1), "mismatches": mism}
        # reclaim the verify sets as we go; the record is the counts
        for f_ in os.listdir(os.path.join(VERIFY, f"base{b:02d}")):
            if f_.endswith(".u64"):
                os.remove(os.path.join(VERIFY, f"base{b:02d}", f_))

    total = time.perf_counter() - run_t0
    print(f"{'ALL BASES VERIFIED' if all_ok else '*** FAILURES ***'}"
          f"  (total {total/3600:.2f} h)")
    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with open(os.path.join(log_dir, f"verify_{ts}.json"), "w") as f:
        json.dump({"purpose": "Level 3.5 independent re-derivation",
                   "all_verified": all_ok, "results": results,
                   "total_time_s": round(total, 1),
                   "timestamp_utc": datetime.now(timezone.utc).isoformat()},
                  f, indent=1)
    if all_ok:
        shutil.rmtree(VERIFY, ignore_errors=True)
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
