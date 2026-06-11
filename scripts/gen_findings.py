"""Emit the public findings tables straight from the audit record.

Every number in report/findings_summary.md and the README result table is
generated from logs/audit_*.json (which was itself derived from the manifests
and the OEIS snapshot) so no term value is ever transcribed by hand.

    python scripts/gen_findings.py > <out>
"""
import glob
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    audit_path = sorted(glob.glob(
        os.path.join(PROJECT_ROOT, "logs", "audit_*.json")))[-1]
    with open(audit_path) as f:
        audit = json.load(f)
    with open(os.path.join(PROJECT_ROOT, "data", "family_data.json")) as f:
        family = json.load(f)

    table = audit["table"]
    print("## README result table\n")
    print("| Sequence | Base | Known before | Now known to | New terms |")
    print("|---|---|---|---|---|")
    total = 0
    for sid in sorted(table, key=lambda s: table[s]["base"]):
        t = table[sid]
        k = len(t["new_terms"])
        total += k
        lo, hi = t["new_terms"][0][0], t["new_terms"][-1][0]
        rng = f"a({lo})" if lo == hi else f"a({lo})-a({hi})"
        print(f"| [{sid}](https://oeis.org/{sid}) | {t['base']} "
              f"| a({t['published_frontier']}) | a({t['new_frontier']}) "
              f"| {rng} ({k}) |")
    print(f"\ntotal new terms: {total}\n")

    print("## Per-base new-term blocks\n")
    for sid in sorted(table, key=lambda s: table[s]["base"]):
        t = table[sid]
        name = family[sid]["name"]
        print(f"### {sid} (base {t['base']}): {name}\n")
        print("```")
        for n, v in t["new_terms"]:
            print(f"a({n}) = {v:,}")
        print("```\n")

    print("## DATA suffixes for submission drafts "
          "(append after the current last term)\n")
    for sid in sorted(table, key=lambda s: table[s]["base"]):
        t = table[sid]
        last_pub = family[sid]["terms"][-1]
        suffix = ", ".join(str(v) for _, v in t["new_terms"])
        print(f"{sid}: current DATA ends ...{last_pub}; append: {suffix}")
        print(f"  extensions line: a({t['new_terms'][0][0]})"
              + (f"-a({t['new_terms'][-1][0]})"
                 if len(t["new_terms"]) > 1 else "")
              + " from ~~~~")
        print(f"  full data ({t['data_chars']} chars): {t['data_string']}\n")


if __name__ == "__main__":
    main()
