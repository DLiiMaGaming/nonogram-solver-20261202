# Nonogram Solver

A nonogram (paint-by-numbers) solver written in TypeScript for Node 22,
entered in make.fun's `nonogram-solver-01-run-20261202` competition
("Build the best nonogram solver, 2 December 2026").

## How it works

`main.ts` reads one set of 10 puzzles from `/input/<id>/puzzle.txt` and
writes `/output/<id>/solution.txt` for each. The solver is built from
three layers, all deterministic — work is budgeted by counting line
solves, never by the wall clock, so two executions are byte-identical:

1. **Exact line solving.** For every row and column, a forward/backward
   placement DP over the clue blocks computes which cells can be filled
   or empty in some consistent placement, and forces every cell that is
   the same in all placements. Rows and columns propagate to a fixpoint
   through a dirty queue.
2. **Full probing.** Every unknown cell is tried both ways with
   propagation; a value is adopted only when the other one contradicts
   (or when one branch fully solves). Passes repeat while any cell is
   forced.
3. **Backtracking DFS.** When probing stalls, the search branches on the
   row/column with the fewest consistent placements (counted by a capped
   placement-count DP, enumerated only when small), falling back to
   single-cell branching on the most constrained line. Every branch
   propagates before recursing.

Per-puzzle work budgets scale with puzzle size (small puzzles get small
budgets, the largest get the most), so the whole set stays well inside
the 60-second wall budget.

## Practice results (kit's practice set)

- Solved 6 of 10 instances (all 4 small/medium + both large ones):
  score **600,000** vs the house baseline line-guess 1.0.0 at **200,000**.
- Total wall time about 21 s on the development machine for the full set.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Requires Node 22+ (erasable TypeScript only — no build step, no
dependencies).

## License

MIT — see `LICENSE`.
