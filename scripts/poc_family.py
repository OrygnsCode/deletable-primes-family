"""POC gate for the deletable-prime family (bases 3-12): prove the definition.

Two independent methods per base:
  forward : level n = primes formed by inserting one digit into a level n-1
            member (no leading zero). Complete because insertion is the exact
            inverse of deletion.
  backward: level n = n-digit primes where deleting some digit (no leading
            zero left) lands in level n-1.

Both must agree with each other (counts AND sets) and with the published OEIS
terms, for every base, as far as is cheap with sympy. Level 1 = primes < b.

    python scripts/poc_family.py
"""
import json
import os
import sys

from sympy import isprime, primerange

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKWARD_RANGE_CAP = 3 * 10 ** 7      # max b^n for the backward full scan
FORWARD_CAND_CAP = 10 ** 6            # max len(prev)*n*b for forward isprime


def to_digits(x, b):
    d = []
    while x:
        d.append(x % b)
        x //= b
    return d[::-1]


def from_digits(d, b):
    v = 0
    for x in d:
        v = v * b + x
    return v


def forward_level(prev, n, b):
    out = set()
    for q in prev:
        dq = to_digits(q, b)            # n-1 digits
        for pos in range(n):
            for dig in range(b):
                if pos == 0 and dig == 0:
                    continue            # would create a leading zero
                cand = dq[:pos] + [dig] + dq[pos:]
                v = from_digits(cand, b)
                if v not in out and isprime(v):
                    out.add(v)
    return out


def backward_level(prev, n, b):
    out = set()
    for p in primerange(b ** (n - 1), b ** n):
        dp = to_digits(p, b)
        for i in range(n):
            if i == 0 and dp[1] == 0:
                continue                # deletion would leave a leading zero
            v = from_digits(dp[:i] + dp[i + 1:], b)
            if v in prev:
                out.add(p)
                break
    return out


def main():
    with open(os.path.join(HERE, "data", "family_data.json")) as f:
        family = json.load(f)

    all_ok = True
    for sid, info in sorted(family.items()):
        b, published = info["base"], info["terms"]
        prev = {p for p in primerange(2, b)}    # level 1
        if len(prev) != published[0]:
            print(f"base {b}: a(1) {len(prev)} != published {published[0]}")
            all_ok = False
            continue
        checked = ["a(1) ok"]
        n = 2
        while n <= len(published):
            fwd_cost = len(prev) * n * b
            bwd_cost = b ** n
            if fwd_cost > FORWARD_CAND_CAP:
                break
            fwd = forward_level(prev, n, b)
            modes = "fwd"
            if bwd_cost <= BACKWARD_RANGE_CAP:
                bwd = backward_level(prev, n, b)
                if fwd != bwd:
                    print(f"base {b} n={n}: FWD/BWD SET MISMATCH "
                          f"({len(fwd)} vs {len(bwd)})")
                    all_ok = False
                    break
                modes = "fwd+bwd"
            if len(fwd) != published[n - 1]:
                print(f"base {b} n={n}: count {len(fwd)} != published "
                      f"{published[n - 1]}  *** FAIL ***")
                all_ok = False
                break
            checked.append(f"n={n}({modes})")
            prev = fwd
            n += 1
        print(f"base {b:>2}: verified a(1)..a({n - 1}) vs published"
              f"  [{checked[-1]}]")

    print("\nALL BASES PASS" if all_ok else "\n*** FAILURES ABOVE ***")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
