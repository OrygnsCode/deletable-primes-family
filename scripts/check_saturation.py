"""Same-day OEIS re-check before drafting submissions.

Fetches all ten family entries live and compares against the banked snapshot
(data/family_data.json): exact term values (not just counts), offset, and
keyword. Also scans the entry's links for a manual b-file (bNNNNNN.txt),
which would have to be extended alongside DATA if present. Saves the live
copy to data/family_live_<ts>.json; never touches the snapshot.

    python scripts/check_saturation.py
"""
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fetch(seq_id):
    out = subprocess.run(
        ["curl", "-s", f"https://oeis.org/search?q=id:{seq_id}&fmt=json"],
        capture_output=True, text=True, timeout=30).stdout
    d = json.loads(out)
    return d[0] if isinstance(d, list) else d["results"][0]


def main():
    with open(os.path.join(PROJECT_ROOT, "data", "family_data.json")) as f:
        snap = json.load(f)

    problems, live = [], {}
    for sid, info in sorted(snap.items(), key=lambda kv: kv[1]["base"]):
        r = fetch(sid)
        terms = [int(x) for x in r["data"].split(",")]
        off = int(str(r.get("offset", "1")).split(",")[0])
        kw = r.get("keyword", "")
        links = " ".join(r.get("link", []))
        bfile = bool(re.search(rf"b{sid[1:]}\.txt", links))
        live[sid] = {"base": info["base"], "terms": terms, "offset": off,
                     "keyword": kw, "manual_bfile": bfile}

        same_terms = terms == info["terms"]
        if not same_terms:
            problems.append(f"{sid}: terms CHANGED since snapshot "
                            f"(now {len(terms)}, snapshot {len(info['terms'])})")
        if off != info["offset"]:
            problems.append(f"{sid}: offset changed {info['offset']} -> {off}")
        if "more" not in kw.split(","):
            problems.append(f"{sid}: keyword no longer contains 'more' ({kw})")
        if bfile:
            problems.append(f"{sid}: has a MANUAL b-file -- must be extended too")
        print(f"{sid} base {info['base']:>2}: {len(terms)} terms "
              f"{'UNCHANGED' if same_terms else 'CHANGED!'}; "
              f"keyword [{kw}]; manual b-file: {'YES' if bfile else 'no'}")
        time.sleep(1.0)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = os.path.join(PROJECT_ROOT, "data", f"family_live_{ts}.json")
    with open(out, "w") as f:
        json.dump({"fetched_utc": datetime.now(timezone.utc).isoformat(),
                   "problems": problems, "entries": live}, f, indent=1)
    print(f"\nsaved: {out}")
    print("SATURATION:", "ALL TEN UNCHANGED -- CLEAR TO DRAFT" if not problems
          else f"*** {len(problems)} ISSUES ***")
    for p in problems:
        print(" -", p)
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())
