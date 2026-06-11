"""Pre-submission audit: re-derive every claim from primary artifacts.

No number in any submission draft may come from chat or memory. This script
rebuilds the full claim table from the four primary sources and fails loudly
on any inconsistency:

  1. <work dir>/baseNN/manifest.json              (the banked counts)
  2. data/family_data.json                        (OEIS snapshot, 2026-06-10)
  3. logs/gates_*.json + logs/verify_*.json       (Level 2 + Level 3.5 records)
  4. logs/sweep_*.json                            (final sweep run)

Checks per base: manifest contiguity 1..max; manifest == published for every
published n; a(1) == pi(b-1); ratio trend guard on every new term; gates PASS
with matching counts; verify VERIFIED with target == manifest max and zero
mismatches; sweep-log values == manifest values; retained set files have
size == count*8. Plus: exact DATA-string length per extended sequence vs the
A096235 calibration (published 2026-06-11 with all 40 terms in DATA, no
b-file).

    python scripts/audit_terms.py
"""
import glob
import json
import os
import sys
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work")
SMALL_PRIMES = (2, 3, 5, 7, 11)

# published terms of A096235 (base 2), straight from the OEIS entry that was
# accepted WITHOUT a manual b-file -- calibration for the DATA-length limit
A096235 = [2, 2, 3, 4, 6, 9, 17, 26, 44, 76, 129, 232, 401, 707, 1247, 2208,
           3879, 6913, 12233, 21770, 38786, 68729, 122487, 218946, 390967,
           699798, 1252556, 2241956, 4016663, 7195076, 12903270, 23153195,
           41525954, 74575196, 133950990, 240688630, 432644359, 778115942,
           1399833599, 2519293051]


def latest(pattern):
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "logs", pattern)))
    return files[-1] if files else None


def main():
    problems = []

    def check(ok, msg):
        tag = "ok " if ok else "FAIL"
        print(f"  [{tag}] {msg}")
        if not ok:
            problems.append(msg)

    with open(os.path.join(PROJECT_ROOT, "data", "family_data.json")) as f:
        family = json.load(f)
    gates_path, verify_path, sweep_path = (latest("gates_*.json"),
                                           latest("verify_*.json"),
                                           latest("sweep_*.json"))
    with open(gates_path) as f:
        gates = json.load(f)
    with open(verify_path) as f:
        verify = json.load(f)
    with open(sweep_path) as f:
        sweep = json.load(f)
    print(f"sources: {os.path.basename(gates_path)}, "
          f"{os.path.basename(verify_path)}, {os.path.basename(sweep_path)}")
    check(gates.get("all_pass") is True, "gates log: all_pass is true")
    check(verify.get("all_verified") is True, "verify log: all_verified is true")

    table = {}
    total_new = 0
    for sid, info in sorted(family.items(), key=lambda kv: kv[1]["base"]):
        b, published = info["base"], info["terms"]
        frontier = len(published)
        print(f"\n=== {sid} (base {b}), published frontier a({frontier}) ===")
        check(info["offset"] == 1, "offset is 1")
        check(published[0] == sum(1 for p in SMALL_PRIMES if p < b),
              f"a(1) = {published[0]} == pi({b}-1)")

        mpath = os.path.join(WORK, f"base{b:02d}", "manifest.json")
        with open(mpath) as f:
            counts = {int(k): v for k, v in json.load(f)["counts"].items()}
        top = max(counts)
        check(sorted(counts) == list(range(1, top + 1)),
              f"manifest contiguous 1..{top}")
        bad = [n for n in range(1, frontier + 1) if counts[n] != published[n - 1]]
        check(not bad, f"manifest matches ALL {frontier} published terms"
                       + (f" (mismatch at {bad})" if bad else ""))

        new = [(n, counts[n]) for n in range(frontier + 1, top + 1)]
        total_new += len(new)
        for n, v in new:
            r, r_prev = v / counts[n - 1], counts[n - 1] / counts[n - 2]
            check(0.80 * r_prev <= r <= 1.25 * r_prev,
                  f"a({n}) = {v}  ratio {r:.4f} on-trend (prev {r_prev:.4f})")

        g = gates["results"][sid]
        gc = {int(k): v for k, v in g["counts"].items()}
        check(g["verdict"] == "PASS" and g["frontier"] == frontier
              and all(gc.get(n) == published[n - 1]
                      for n in range(1, frontier + 1)),
              "gates: PASS, frontier and all counts match published")
        v_ = verify["results"][sid]
        check(v_["verdict"] == "VERIFIED" and v_["target"] == top
              and not v_["mismatches"],
              f"verify: VERIFIED to a({top}), zero mismatches")
        for t in sweep["results"][sid]["new_terms"]:
            check(counts.get(t["n"]) == t["a_n"],
                  f"sweep log a({t['n']}) == manifest")

        for path in glob.glob(os.path.join(WORK, f"base{b:02d}", "level_*.u64")):
            lvl = int(os.path.basename(path)[6:-4])
            check(os.path.getsize(path) == counts[lvl] * 8,
                  f"set file level {lvl}: size == count*8 "
                  f"({os.path.getsize(path)} == {counts[lvl]}*8)")

        full = ",".join(str(counts[n]) for n in range(1, top + 1))
        table[sid] = {"base": b, "published_frontier": frontier,
                      "new_frontier": top, "new_terms": new,
                      "data_chars": len(full), "data_string": full}
        print(f"  data length with all {top} terms: {len(full)} chars")

    cal = ",".join(map(str, A096235))
    print(f"\ncalibration: A096235 all 40 terms = {len(cal)} chars "
          f"(accepted in DATA, no b-file)")
    for sid, t in table.items():
        if t["data_chars"] > len(cal):
            print(f"  NOTE {sid}: {t['data_chars']} chars exceeds the "
                  f"A096235 precedent -- decide DATA truncation + b-file")

    print(f"\nTOTAL NEW TERMS (derived, not assumed): {total_new}")
    print("AUDIT:", "ALL CHECKS PASSED" if not problems
          else f"*** {len(problems)} FAILURES ***")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = os.path.join(PROJECT_ROOT, "logs", f"audit_{ts}.json")
    with open(out, "w") as f:
        json.dump({"purpose": "pre-submission audit of all claims",
                   "sources": [os.path.basename(p) for p in
                               (gates_path, verify_path, sweep_path)],
                   "total_new_terms": total_new, "problems": problems,
                   "calibration_A096235_chars": len(cal), "table": table,
                   "timestamp_utc": datetime.now(timezone.utc).isoformat()},
                  f, indent=1)
    print(f"record: {out}")
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())
