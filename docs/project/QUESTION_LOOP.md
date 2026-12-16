# Question loop

The thesis is one tree of questions in `docs/project/question_tree.json`.
`scripts/maintenance/question_tree.py check` enforces the rules below.
`scripts/maintenance/question_tree.py build --out <page.html>` makes the page.

## Rules the check enforces

- Every question has an id, a parent (one root), a kind, a status and a reason (`why`).
- An open critical question has `resolve_by` (a measurable criterion), `challenge` (how the question itself could be wrong) and `next`.
- An answered question has `evidence` and `sources` (commit, file, STATUS date).
- Every paper is an arXiv id that is in `docs/project/references.md`.
- Every `depends_on` id exists.

## The loop, after each result or new idea

1. Respond. Put the new fact on the question it answers. Change the status only when `resolve_by` is met.
2. Group. If a question has no parent that fits, ask which pipeline stage or risk it belongs to before you add a branch.
3. Explore. For each open critical question, search the references first, then new papers. Add a paper to `references.md` (marked checked or to verify) before the ledger cites it.
4. Challenge. Read the `challenge` of each open critical question. If a result shows the question was framed wrong, rewrite the question. Do not bend the measurement to fit the old wording.
5. Fit. Check `depends_on`: a question cannot be answered while a question it depends on is open. Look for pieces that contradict each other.
6. Record. Run `check`, run `build`, commit the ledger with the evidence.
