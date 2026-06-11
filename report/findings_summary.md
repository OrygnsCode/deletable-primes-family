# Findings: 41 new terms across A096236-A096245

Computed 2026-06-11 on a single workstation GPU (NVIDIA RTX 5080, 16 GB).
Every value below is generated from the run manifests by `scripts/audit_terms.py`
and `scripts/gen_findings.py`; nothing is transcribed by hand. The published
prefixes come from the OEIS snapshot `data/family_data.json` (fetched
2026-06-10, re-checked live 2026-06-11 with no changes to any of the ten
entries).

## Summary

| Sequence | Base | Known before | Now known to | New terms |
|---|---|---|---|---|
| [A096236](https://oeis.org/A096236) | 3 | a(26) | a(35) | a(27)-a(35) (9) |
| [A096237](https://oeis.org/A096237) | 4 | a(18) | a(20) | a(19)-a(20) (2) |
| [A096238](https://oeis.org/A096238) | 5 | a(17) | a(24) | a(18)-a(24) (7) |
| [A096239](https://oeis.org/A096239) | 6 | a(13) | a(15) | a(14)-a(15) (2) |
| [A096240](https://oeis.org/A096240) | 7 | a(14) | a(19) | a(15)-a(19) (5) |
| [A096241](https://oeis.org/A096241) | 8 | a(11) | a(14) | a(12)-a(14) (3) |
| [A096242](https://oeis.org/A096242) | 9 | a(10) | a(15) | a(11)-a(15) (5) |
| [A096243](https://oeis.org/A096243) | 10 | a(11) | a(12) | a(12) (1) |
| [A096244](https://oeis.org/A096244) | 11 | a(10) | a(15) | a(11)-a(15) (5) |
| [A096245](https://oeis.org/A096245) | 12 | a(9) | a(11) | a(10)-a(11) (2) |

Total: 41 new terms.

## New terms

### A096236 (base 3): Number of n-digit base-3 deletable primes

```
a(27) = 12,880,606
a(28) = 25,513,097
a(29) = 50,592,761
a(30) = 100,474,328
a(31) = 199,784,415
a(32) = 397,803,026
a(33) = 792,771,729
a(34) = 1,581,115,299
a(35) = 3,154,049,796
```

### A096237 (base 4): Number of n-digit base-4 deletable primes

```
a(19) = 1,371,890,610
a(20) = 4,994,132,480
```

### A096238 (base 5): Number of n-digit base-5 deletable primes

```
a(18) = 10,933,762
a(19) = 29,685,922
a(20) = 81,040,437
a(21) = 222,584,592
a(22) = 614,519,270
a(23) = 1,702,322,973
a(24) = 4,734,931,505
```

### A096239 (base 6): Number of n-digit base-6 deletable primes

```
a(14) = 1,471,667,294
a(15) = 8,140,250,340
```

### A096240 (base 7): Number of n-digit base-7 deletable primes

```
a(15) = 21,873,486
a(16) = 76,070,074
a(17) = 266,644,049
a(18) = 941,226,179
a(19) = 3,343,165,343
```

### A096241 (base 8): Number of n-digit base-8 deletable primes

```
a(12) = 183,964,478
a(13) = 1,107,973,118
a(14) = 6,756,349,166
```

### A096242 (base 9): Number of n-digit base-9 deletable primes

```
a(11) = 5,056,361
a(12) = 22,726,556
a(13) = 103,351,642
a(14) = 475,048,816
a(15) = 2,203,389,725
```

### A096243 (base 10): Number of n-digit base-10 deletable primes

```
a(12) = 5,018,716,664
```

### A096244 (base 11): Number of n-digit base-11 deletable primes

```
a(11) = 5,842,191
a(12) = 25,557,881
a(13) = 112,824,205
a(14) = 502,028,456
a(15) = 2,247,889,251
```

### A096245 (base 12): Number of n-digit base-12 deletable primes

```
a(10) = 797,302,047
a(11) = 8,060,890,618
```

## Verification record

The run records in this folder are the primary evidence:

- `gates_20260611T081049Z.json`: all 139 published terms of the ten sequences
  reproduced from scratch by the production pipeline before any new term was
  attempted (all_pass true, about 9.5 minutes total).
- `sweep_20260611T182454Z.json`: the final sweep run. Terms computed by
  earlier sweep runs were already banked in the per-base manifests and were
  skipped, so this record lists the 14 terms new to that run; the manifests
  carry all 41.
- `verify_20260611T195117Z.json`: full independent re-derivation of all ten
  bases from level 1 in a fresh work directory with perturbed execution
  (different bucket budget, chunk sizes, and flush cadence; small levels
  routed through the other engine path). All ten bases VERIFIED with zero
  mismatches, 4,166 seconds total.
- `audit_20260611T224505Z.json`: the pre-submission audit. For every base it
  re-checks manifest contiguity, exact agreement with all published terms,
  the a(1) = pi(b-1) convention, growth-ratio trend for every new term,
  agreement between gates, sweep, verify, and the manifests, and the
  size = count * 8 invariant on retained set files. All checks passed.

Growth ratios stay smooth through every extension: base 3 rises gently
toward 2 (1.9788 at a(27) to 1.9948 at a(35)), base 10 sits near 8 (8.0662
at a(12)), base 12 near 10 (10.1102 at a(11)), each continuing its
published trend.

## A note on b-files

All ten extended sequences still fit their complete term lists in the OEIS
DATA section: the longest is A096236 at 214 characters, which is shorter
than the 241 characters of A096235's published 40-term DATA. No b-files are
required; OEIS synthesizes them from DATA.
