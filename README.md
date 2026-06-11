# Deletable primes in bases 3 through 12: extending ten OEIS sequences

Forty-one new terms across OEIS A096236 through A096245, the counts of n-digit
deletable primes in bases 3 through 12, computed and independently verified on
a single workstation GPU with one shared pipeline.

## Result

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

Every new value is listed in `report/findings_summary.md`. The largest single
level counted 8,140,250,340 deletable primes (base 6, 15 digits).

Write a prime in base b. It is a deletable prime if you can remove its digits
one at a time, never creating a leading zero, so that every intermediate
number is also prime, all the way down to a single-digit prime. Each sequence
A09623x counts how many deletable primes have exactly n digits in its base.
This is the base-b generalization of
[A096235](https://oeis.org/A096235) (base 2), which was extended to a(40) by
the companion repository
[deletable-primes-a096235](https://github.com/OrygnsCode/deletable-primes-a096235).

## How it works

Level n is the set of n-digit deletable primes in base b. An n-digit prime
belongs to level n exactly when deleting some digit (without creating a
leading zero) gives a member of level n-1, so level n-1 is all the
information needed to build level n.

For bases 3 and up these sets are sparse in their ranges, so instead of
enumerating all n-digit primes and testing deletions (the natural method in
base 2), the pipeline runs forward: insert every possible digit at every
position of every member of level n-1, and keep the candidates that are
prime. Deleting the inserted digit recovers the parent, so every prime
candidate is a level-n member, and every level-n member arises this way
because insertion inverts deletion. The same prime can arise from several
parents, so candidates are deduplicated. Sets are stored as sorted arrays of
64-bit integers, streamed to disk in value order.

Primality is decided on the GPU by a deterministic Miller-Rabin test with the
7-witness Sinclair base set in Montgomery arithmetic, exact for all inputs
below 2^64; the engine refuses inputs at or above 2^63, comfortably above
every level computed here.

Two independent engine paths produce byte-identical set files and the driver
picks between them by candidate count: a bucketed path that deduplicates
candidates per value range before testing (cheap for small levels), and an
MR-first path that tests immediately and only spills the roughly 6-8 percent
of candidates that survive, deduplicating per value-range file afterwards
(much faster at scale). Every level is written atomically and checkpointed to
a per-base manifest, so interrupted runs resume exactly.

## Reproduce

Requirements: Python 3, numpy, cupy (CUDA), sympy for the proof-of-concept
and tests, and curl for the OEIS fetch scripts. The runs here used an NVIDIA
RTX 5080 with 16 GB. Set the `DELETABLE_WORK` environment variable to a fast
drive with room for the set files (the deepest retained levels are about
25 GB each); it defaults to a `work/` folder in the project.

Run everything from the repository root.

Prove the definition against an independent implementation (sympy, both
forward and backward methods, checked against the published values for all
ten bases):

```
python scripts/poc_family.py
```

Reproduce all 139 published terms of the ten sequences from scratch (the
hard gate; everything later starts from these verified sets):

```
python scripts/run_gates.py
```

Extend every base while levels stay affordable, then independently re-derive
every banked term in a fresh directory with perturbed execution parameters:

```
python scripts/run_sweep.py
python scripts/run_verify.py
```

Cross-check every claim against the manifests and run records, and diff the
live OEIS entries against the snapshot:

```
python scripts/audit_terms.py
python scripts/check_saturation.py
```

## Verification

These are counts, so the failure mode that matters is a silent miscount. The
guards:

- 65 unit tests, including the level sets checked element-for-element against
  an independent sympy implementation for all ten bases, the two engine paths
  pinned byte-identical across bases and parameter choices, and the
  Miller-Rabin kernel checked exhaustively against a sieve below 2 million
  and against sympy in bands up to just under 2^63. Run them with
  `python -m pytest tests/ -v`.
- All 139 published terms across the ten sequences reproduced from scratch as
  a hard gate before any new term was accepted.
- Every new term passed a growth-ratio guard against its base's trend before
  the climb continued on top of it.
- After the sweep, every base was re-derived from level 1 in a fresh work
  directory with different bucket budgets, chunk sizes, and flush cadence,
  routing small levels through the other engine; all levels matched with zero
  mismatches.
- Set files must satisfy size = count * 8 exactly, and a final audit script
  re-derives every published claim from the manifests and run records.

Full details and the run records are in `report/`.

## Layout

```
scripts/   the engines, the generator, production and verification runs
tests/     unit and equivalence tests
data/      the OEIS snapshot the gates compare against
report/    findings summary and the run records (gates, sweep, verify, audit)
```

## Author

Daniel Okwor, Orygn LLC, Houston TX. Contact: daniel@orygn.tech.

Implementation tools include CUDA, Python with NumPy and CuPy, and
AI-assisted code development. The author is responsible for all results.

## License

MIT. See LICENSE.
