"""Fetch full OEIS entries for the deletable-prime family (bases 3-12).

Saves complete DATA arrays, names, keywords, and comments to
data/family_data.json for the feasibility model, and prints per-base growth
ratios fitted from the published terms. Also re-verifies saturation (term
counts unchanged vs the 2026-06-10 scout).
"""
import json
import os
import subprocess
import time

BASES = {
    "A096236": 3, "A096237": 4, "A096238": 5, "A096239": 6, "A096240": 7,
    "A096241": 8, "A096242": 9, "A096243": 10, "A096244": 11, "A096245": 12,
}
# term counts seen in the 2026-06-10 scout, for the saturation re-check
SCOUT_COUNTS = {
    "A096236": 26, "A096237": 18, "A096238": 17, "A096239": 13, "A096240": 14,
    "A096241": 11, "A096242": 10, "A096243": 11, "A096244": 10, "A096245": 9,
}

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fetch(seq_id):
    out = subprocess.run(
        ["curl", "-s", f"https://oeis.org/search?q=id:{seq_id}&fmt=json"],
        capture_output=True, text=True, timeout=30).stdout
    d = json.loads(out)
    return d[0] if isinstance(d, list) else d["results"][0]


def main():
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    family = {}
    print(f"{'ID':<9} {'b':>2} {'n_max':>5} {'a(n_max)':>13} {'last ratios':<24} sat")
    for sid, b in BASES.items():
        r = fetch(sid)
        terms = [int(x) for x in r["data"].split(",")]
        off = int(str(r.get("offset", "1")).split(",")[0])
        ratios = [round(terms[i] / terms[i - 1], 3)
                  for i in range(len(terms) - 3, len(terms))
                  if terms[i - 1] > 0]
        sat = "OK" if len(terms) == SCOUT_COUNTS[sid] else "CHANGED!"
        family[sid] = {
            "base": b, "offset": off, "terms": terms,
            "n_max": off + len(terms) - 1,
            "name": r.get("name", ""), "keyword": r.get("keyword", ""),
            "comment": r.get("comment", []),
        }
        print(f"{sid:<9} {b:>2} {family[sid]['n_max']:>5} {terms[-1]:>13} "
              f"{str(ratios):<24} {sat}")
        time.sleep(0.5)

    out_path = os.path.join(HERE, "data", "family_data.json")
    with open(out_path, "w") as f:
        json.dump(family, f, indent=1)
    print(f"\nsaved: {out_path}")

    # a(1) per base should equal pi(b-1) if the convention is "single-digit
    # primes are deletable" (they delete to the empty string). Verify.
    SMALL_PRIMES = {2, 3, 5, 7, 11}
    print("\na(1) convention check (expected = #primes < b):")
    for sid, info in family.items():
        b = info["base"]
        expect = len([p for p in SMALL_PRIMES if p < b])
        got = info["terms"][0] if info["offset"] == 1 else "?"
        flag = "OK" if got == expect else "MISMATCH"
        print(f"  base {b:>2}: a(1)={got} expected {expect}  {flag}")


if __name__ == "__main__":
    main()
