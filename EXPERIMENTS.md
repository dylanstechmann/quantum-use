# Experiment index

No executed quantum simulator or QPU experiments have been recorded yet (`EXP-001` is currently preregistered as `planned`). The initial local-workspace inventory is in [reviews/2026-10-10-initial-inventory.md](reviews/2026-10-10-initial-inventory.md). Potential future tests are kept in [CANDIDATES.md](CANDIDATES.md) and must remain marked untested until executed.

| ID | Project | Question | Execution | Verdict | Report |
| --- | --- | --- | --- | --- | --- |
| EXP-001 | robotics-assignment-qubo | Does noiseless CPU-simulated Penalty-QUBO QAOA (p=1..3) match or outperform exact SciPy HiGHS MILP on 16-variable (4x4) quadratic multi-robot task assignment? | ideal simulator | planned | [EXP-001](experiments/EXP-001.md) |

For a new attempt, copy [EXPERIMENT_TEMPLATE.md](EXPERIMENT_TEMPLATE.md) to `experiments/<ID>.md`, assign a stable ID matching the filename stem, record `Date (UTC)` as `YYYY-MM-DD`, preregister it with verdict `planned`, and add exactly one matching row here. Each report needs its own row with matching `ID`, `Project`, `Execution`, `Verdict`, a substantive `Question`, and a GitHub-compatible local Markdown link `[<ID>](experiments/<ID>.md)` whose link label exactly matches the `ID` column (optional quoted Markdown link titles such as `[<ID>](experiments/<ID>.md "Title")` are allowed; backslashes, percent-encoded path separators `%2F`/`%5C`, unencoded spaces, external URLs, and `../` path segments are rejected).

Remove the em-dash placeholder row when adding the first report; it is valid only for an empty ledger. Update the same report and index row after execution, and keep failed, negative, and inconclusive results in the index.

Validate the ledger structure and cross-file consistency without running any experiment code:

```sh
python3 tools/validate_experiments.py --root .
```
