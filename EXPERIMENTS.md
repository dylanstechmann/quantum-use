# Experiment index

Every executed run recorded below is a local CPU simulation; the `planned` `EXP-005` row is a preregistration that has not been executed. No GPU or physical QPU run is recorded yet. Workspace bottleneck reviews are in [reviews/2026-10-10-initial-inventory.md](reviews/2026-10-10-initial-inventory.md) and [reviews/2026-12-28-portfolio-bottleneck-review.md](reviews/2026-12-28-portfolio-bottleneck-review.md). Potential future tests are kept in [CANDIDATES.md](CANDIDATES.md) and must remain marked untested until executed.

| ID | Project | Question | Execution | Verdict | Report |
| --- | --- | --- | --- | --- | --- |
| EXP-001 | robotics-assignment-qubo | Does noiseless CPU-simulated Penalty-QUBO QAOA (p=1..3) match or outperform exact SciPy HiGHS MILP on 16-variable (4x4) quadratic multi-robot task assignment? | ideal simulator | worked-no-advantage | [EXP-001](experiments/EXP-001.md) |
| EXP-002 | robotics-assignment-qubo | With constraint-preserving mixers (swap, XY; p=1..3) on 4x4 to 8x8 assignments, does noiseless QAOA find an optimum with at most half the scored candidates of restarted local search, and how does it compare with tuned CP-SAT and HiGHS? | ideal simulator | worked-no-advantage | [EXP-002](experiments/EXP-002.md) |
| EXP-003 | robotics-assignment-qubo | Under stricter candidate counting, tabu search, and full-qubit gate noise (n=3..4), plus zero-tuning extrapolated angles at n=9..10, does swap-mixer QAOA (p=2..3) preserve a <= 0.50 candidate ratio and >= 50% noisy feasibility? | noisy simulator | worked-no-advantage | [EXP-003](experiments/EXP-003.md) |
| EXP-004 | regen-workbench-cu2o2-model | On frozen [Cu2O2]2+ active spaces (4o/6o/8o; 8-16 qubits) where active-space CCSD(T) misses 1.6 mHa on 8/9 Hamiltonians vs. C1 singlet (7/9 vs. D2h Ag), can ideal/noisy VQE (UCCSD, k=2 UCCGSD, and spin-penalized HEA) reach chemical accuracy at p_2q=1e-4 with readout mitigation within preregistered QWC shot budgets? | noisy simulator | worked-no-advantage | [EXP-004](experiments/EXP-004.md) |
| EXP-005 | microgrid-mail | On the seven escalated multi-day microgrid instances, can a bounded 16-qubit 4-MG x 4-hour pattern-selection QAOA sample the exact reduced-QUBO ground energy within 4,096 shots on >= 5/7 instances and >= 4/5 seeds for one common depth p=1..3 under both ideal and p_2q=1e-4 noisy Tier-1 simulation? | noisy simulator | planned | [EXP-005](experiments/EXP-005.md) |

For a new attempt, copy [EXPERIMENT_TEMPLATE.md](EXPERIMENT_TEMPLATE.md) to `experiments/<ID>.md`, assign a stable ID matching the filename stem, record `Date (UTC)` as `YYYY-MM-DD`, preregister it with verdict `planned`, and add exactly one matching row here. Each report needs its own row with matching `ID`, `Project`, `Execution`, `Verdict`, a substantive `Question`, and a GitHub-compatible local Markdown link `[<ID>](experiments/<ID>.md)` whose link label exactly matches the `ID` column (optional quoted Markdown link titles such as `[<ID>](experiments/<ID>.md "Title")` are allowed; backslashes, percent-encoded path separators `%2F`/`%5C`, unencoded spaces, external URLs, and `../` path segments are rejected).

Remove the em-dash placeholder row when adding the first report; it is valid only for an empty ledger. Update the same report and index row after execution, and keep failed, negative, and inconclusive results in the index.

Validate the ledger structure and cross-file consistency without running any experiment code:

```sh
python3 tools/validate_experiments.py --root .
```
