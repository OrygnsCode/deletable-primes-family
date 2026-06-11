"""Level 3: the cheap sweep. Climb every base while levels stay cheap.

Per base (ascending), starting from the gate run's frontier sets: build the
next level while
  - the candidate count stays under CAND_BUDGET (keeps any single level to
    roughly <= 45 min at measured rates),
  - values stay under the 2^63 engine limit,
  - and the projected set fits SET_BUDGET and disk; a level whose set would
    be too big is still counted (count-only) as the base's last sweep term.

Every new term gets a growth-ratio sanity check against the base's trend; an
off-trend ratio stops that base for investigation rather than continuing on
top of a suspect level. All counts are checkpointed to the manifest; sets roll
(window of 2). New terms are PROVISIONAL until the verification pass recounts
them via the other engine.

    python scripts/run_sweep.py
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

WORK = os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work")
CAND_BUDGET = 2.5e11                 # max candidates for one sweep level
SET_BUDGET = 4e9                     # max elements for a stored set
DISK_MARGIN = 50 * (1 << 30)         # keep this much free on the work drive
RATIO_LO, RATIO_HI = 0.80, 1.25      # sane bounds vs the previous ratio


def last_stored_level(builder, counts):
    done = [n for n in sorted(counts)
            if n >= 2 and os.path.exists(builder._set_path(n))]
    return done[-1] if done else None


def disk_ok(path, need_bytes):
    return shutil.disk_usage(os.path.dirname(path)).free >= \
        need_bytes + DISK_MARGIN


def sweep_base(b, published):
    builder = FamilyBuilder(b, work_dir=WORK)
    counts = builder._load_manifest()
    last = last_stored_level(builder, counts)
    if last is None:
        print(f"  base {b}: no stored frontier set, run gates first; skipping")
        return []
    prev = builder.load_set(last)
    new_terms = []
    while True:
        n = last + 1
        if counts.get(n) is not None and \
                not os.path.exists(builder._set_path(n)):
            # already computed count-only on a previous run: base is done
            print(f"  a({n}) = {counts[n]} already banked (count-only); "
                  f"base done")
            break
        if builder.b ** n >= 1 << 63:
            print(f"  stop: level {n} exceeds the 2^63 engine limit")
            break
        c_est = len(prev) * n * b
        if c_est > CAND_BUDGET:
            print(f"  stop: level {n} needs {c_est:.1e} candidates "
                  f"(> budget {CAND_BUDGET:.1e})")
            break
        prior_ratio = counts[last] / counts[last - 1]
        projected = prior_ratio * counts[last]
        write_out = (projected <= SET_BUDGET
                     and disk_ok(builder.dir, int(projected * 8)))
        t0 = time.perf_counter()
        count, tmp = builder.build_level(n, prev, write_out=write_out,
                                         method="auto")
        dt = time.perf_counter() - t0
        if write_out:
            builder._finalize_set(n, tmp, count)
        counts[n] = count
        builder._save_manifest(counts)
        ratio = count / counts[last]
        known = (len(published) >= n)
        tag = "known, gate" if known else "*** NEW TERM (provisional) ***"
        print(f"  a({n}) = {count}   ratio {ratio:.4f}   {dt:.1f}s   {tag}")
        sys.stdout.flush()
        if known and count != published[n - 1]:
            print(f"  *** GATE FAILED at known a({n}): published "
                  f"{published[n - 1]} ***  stopping base")
            break
        if not known:
            new_terms.append({"n": n, "a_n": count,
                              "ratio": round(ratio, 4),
                              "time_s": round(dt, 1),
                              "stored_set": write_out})
        if not (RATIO_LO * prior_ratio < ratio < RATIO_HI * prior_ratio):
            print(f"  *** ratio {ratio:.4f} off-trend vs {prior_ratio:.4f}; "
                  f"stopping base for investigation ***")
            break
        old = builder._set_path(n - 2)
        if os.path.exists(old):
            os.remove(old)
        if not write_out:
            print(f"  stop: a({n}) was count-only (set too big for sweep)")
            break
        last = n
        prev = builder.load_set(n)
    return new_terms


def main():
    with open(os.path.join(PROJECT_ROOT, "data", "family_data.json")) as f:
        family = json.load(f)
    run_t0 = time.perf_counter()
    all_new = {}
    total = 0
    for sid, info in sorted(family.items(), key=lambda kv: kv[1]["base"]):
        b = info["base"]
        print(f"=== base {b} ({sid}), published frontier a({info['n_max']}) ===")
        terms = sweep_base(b, info["terms"])
        all_new[sid] = {"base": b, "new_terms": terms}
        total += len(terms)
        print()
    dt = time.perf_counter() - run_t0
    print(f"SWEEP COMPLETE: {total} new provisional terms in {dt/3600:.2f} h")

    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record = {"purpose": "Level 3 cheap sweep (terms PROVISIONAL until "
                         "recounted by the other engine)",
              "total_new_terms": total, "time_s": round(dt, 1),
              "cand_budget": CAND_BUDGET, "set_budget": SET_BUDGET,
              "results": all_new,
              "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    path = os.path.join(log_dir, f"sweep_{ts}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=1)
    print(f"record: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
