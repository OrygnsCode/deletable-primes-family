"""Frontier projection for the family campaign: how far per base, how long.

Model (forward construction, the method the POC just validated):
  per level n: candidates C_n ~= a(n-1) * n * b   (insert any digit anywhere)
  time(n) = C_n / R, with R = effective GPU candidate-processing rate
            (generate + small-prime screen + Miller-Rabin + bucketed dedup).
  R is the one unmeasured parameter: planned conservatively at 1e8/s and
  mid at 3e8/s, to be pinned by a Phase-1 microbenchmark.

Constraints:
  - values must stay below 2^64 (GPU 64-bit arithmetic, primesieve ceiling)
  - the level n-1 set must be stored whole as the predecessor:
      solid cap  8*a(n-1) <= 350 GB (D: alone, comfortable)
      heroic cap 8*a(n-1) <= 700 GB (D: + E: spanning)
    (the final level is count-only and never stored)
  - per-level time at the conservative rate:
      solid <= 6 h, heroic <= 36 h
  - growth ratio g = last published ratio, held constant (deep levels +-20-30%)
"""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_CONS, R_MID = 1e8, 3e8
SOLID_PRED, HEROIC_PRED = 350e9 / 8, 700e9 / 8
SOLID_H, HEROIC_H = 6.0, 36.0
U64 = float(2 ** 64)


def project(base, terms):
    g = terms[-1] / terms[-2]
    F = len(terms)                       # published frontier index (offset 1)
    a = {F: float(terms[-1])}
    rows = []
    n = F + 1
    cum_cons = 0.0
    while True:
        if base ** n >= U64:
            break
        pred = a[n - 1]
        cand = pred * n * base
        hours_cons = cand / R_CONS / 3600
        tier = None
        if pred <= SOLID_PRED and hours_cons <= SOLID_H:
            tier = "solid"
        elif pred <= HEROIC_PRED and hours_cons <= HEROIC_H:
            tier = "heroic"
        else:
            break
        a[n] = pred * g
        cum_cons += hours_cons
        rows.append((n, tier, a[n], hours_cons, cand / R_MID / 3600))
        n += 1
    return g, F, rows


def fmt_h(h):
    return f"{h*60:.0f}m" if h < 1 else f"{h:.1f}h"


def main():
    with open(os.path.join(HERE, "data", "family_data.json")) as f:
        family = json.load(f)

    tot_solid = tot_heroic = 0
    tot_h_cons = tot_h_mid = 0.0
    print(f"{'base':>4} {'g':>5} {'now':>4} {'solid->':>8} {'heroic->':>9} "
          f"{'+terms':>7} {'time cons':>10} {'time mid':>9}")
    for sid, info in sorted(family.items(), key=lambda kv: kv[1]["base"]):
        b, terms = info["base"], info["terms"]
        g, F, rows = project(b, terms)
        solid_n = max((n for n, t, *_ in rows if t == "solid"), default=F)
        heroic_n = max((n for n, t, *_ in rows), default=F)
        h_cons = sum(r[3] for r in rows)
        h_mid = sum(r[4] for r in rows)
        ts, th = solid_n - F, heroic_n - F
        tot_solid += ts
        tot_heroic += th
        tot_h_cons += h_cons
        tot_h_mid += h_mid
        print(f"{b:>4} {g:>5.2f} {F:>4} {solid_n:>8} {heroic_n:>9} "
              f"+{ts}/+{th:<4} {fmt_h(h_cons):>10} {fmt_h(h_mid):>9}")
        for n, tier, an, hc, hm in rows:
            print(f"       n={n:<3} {tier:<7} a~{an:9.2e}  "
                  f"{fmt_h(hc):>7} cons / {fmt_h(hm):>6} mid")
    print(f"\nTOTAL new terms: +{tot_solid} solid, +{tot_heroic} incl heroic")
    print(f"TOTAL compute (all heroic levels): {tot_h_cons:.0f} h conservative"
          f" / {tot_h_mid:.0f} h mid-rate")


if __name__ == "__main__":
    main()
