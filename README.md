# knapsack-blitz-solver

[![repo: Nugroho281/knapsack-blitz-solver](https://img.shields.io/badge/repo-Nugroho281%2Fknapsack--blitz--solver-blue)](https://github.com/Nugroho281/knapsack-blitz-solver)

Exact 0/1 knapsack solver for the make.fun bounty
**0/1 Knapsack Blitz — Fastest Solver Wins**
(`u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313`).

`main.py` (Python 3.13, pure stdlib) reads the batch from `/input/<id>.in`
and writes one maximum total value per case to `/output/<id>.out`.

## How it wins on CPU time

Ranking is purely CPU time, so the solver picks the cheapest *exact* method
per case instead of running one generic DP:

- **All fit** → sum of values.
- **Small capacity (W ≤ 4096)** → first drop to the top `floor(W/w)` values
  per weight (exact: at most that many items of one weight can ever fit).
- **n ≤ 12** → meet-in-the-middle (subsets packed into single ints).
- **n ≤ 30** → dominance-pruned Pareto frontier (cap 800), else MITM.
- **n·W ≤ 2,000,000** → Pareto frontier (cap 2000), else DP over capacities.
- **n·total-value ≤ 2,000,000** → DP over values, with items of equal value
  handled as a group: the `t` lightest of a value-group are always the best
  way to gain `t·v` value, and groups of ≥ 32 items use an exact
  divide-and-conquer min-plus transition (monotone argmin).

The frontier keeps one pair per weight (max value only) with values strictly
increasing in weight, merges with `sorted()`, and only touches pairs that can
still take the current item (`bisect` prefix cut). For small capacities
(W ≤ 4096) items are processed heaviest-first, which keeps the frontier small
during the expensive early steps (measured 1.6× faster on the practice set).

## Verification

- All 4 kit examples byte-identical (`grade-local --driver process`).
- 15 hand-built edge cases (N=0, W=0, all too heavy, exact fit, value 0,
  equal items, greedy-trap, double-take trap, W=10¹⁸) match brute force.
- ~7,000 randomized brute-force cross-checks of every solver
  (frontier, grouped DP-over-values, MITM, bucket reduction): 0 mismatches.
- 10 synthetic hidden-shaped test files (1,500 small cases, 3×15,000-item
  all-fit, N=20,000/W=60, N=150/W=8000, N=500 values 1–4, MITM cases
  including value ≈ weight/1000): all byte-identical to independently
  computed references.
