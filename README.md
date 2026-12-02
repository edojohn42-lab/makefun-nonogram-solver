# Nonogram Solver

`main.ts` answers a whole set of 10 nonogram instances in one run: it reads
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` for each.

Method: an exact automaton-DP line solver iterated to a fixed point, then
depth-first search with propagation at every node, probing-based branching
(a trial value that contradicts is a forced move), consensus fixing, and
deterministic integer work budgets — no clock reads, so repeated runs are
byte-identical and no run can time out.
