# Development roadmap — quantum-use

Last updated: `2027-01-02` (AI-assisted draft; owner review pending).

`quantum-use` is a personal hobby and learning evidence ledger for quantum-computing experiments across the owner's projects. Its job is to test specific, preregistered hypotheses against strong classical baselines, keep negative and inconclusive results intact, and stop or defer lines of work when simpler classical methods already solve the problem.

## Current baseline

- **Executed experiments (all agent-run, `Human review: not reviewed`, verdict `worked-no-advantage`):**
  - [`EXP-001`](experiments/EXP-001.md): 16-qubit (4x4) Penalty-QUBO QAOA vs. `SciPy HiGHS` MILP (`Project decision: defer`).
  - [`EXP-002`](experiments/EXP-002.md): Constraint-preserving `swap` and `xy` QAOA mixers on `n = 4..8` vs. tuned `OR-Tools CP-SAT`, `HiGHS`, and restarted local search (`Project decision: continue research` under the preregistered rule, with caveats: failed stricter candidate counting at `n = 4..7`, barely under `0.50` at `n = 8`, and its simple two-qubit gate-error tolerance `1.2e-4` at `n = 8` is tighter than the `7.9e-4` Helios average cited in `EXP-002` but close to a reported `8.4e-5` trapped-ion estimate).
  - [`EXP-003`](experiments/EXP-003.md): The `swap` circuit with gate noise at `n = 3, 4` and with angles extrapolated to `n = 9, 10`, vs. tabu search (`Project decision: defer`). Tabu search needed fewer candidates in the median than every configuration, even without noise. The best one stayed below `0.50` against plain local search at `n = 9` (`0.43`) but not at `n = 10` (`0.63`).
  - [`EXP-004`](experiments/EXP-004.md): `[Cu2O2]2+` active-space (`4o`/`6o`/`8o`; `8–16` qubits) ideal/noisy VQE (`UCCSD`, `k=2` `D2h` `UCCGSD`, spin-penalized local `QNP-HEA`) and analytical QPE scaling vs. exact `PySCF` `CASCI` (`Project decision: defer`). While `2-UCCGSD` cleared every noiseless gate (`0.00 mHa`, `5/5` seeds, QWC shots within caps), all 3 ansatze failed decisively at `p_2q = 1e-4` with REM (`+8.92` to `+1,004.83 mHa`, `0/135` noisy seeds `<= 1.6 mHa`), exact `PySCF` `CASCI` solved all 9 in `0.272–0.830 s`, and Pauli-LCU QPE requires `1.10e7–2.89e8` T gates per single QPE run.
- **Next planned phase:** Owner review of the completed Phase 4 Tier-0 classical grounding on `microgrid-mail` ([2027-01-01 grounding review](reviews/2027-01-01-microgrid-tier0-grounding.md)), plus the owner-gated `EXP-005` preregistration it requires, now drafted as `planned` at [`experiments/EXP-005.md`](experiments/EXP-005.md) with owner review/merge and execution still pending. Under the precommitted strict criterion (`<= 0.50%` certified nonlinear gap AND `<= 60.0 s` solve time, no grace) the gate returned `bottleneck_requires_exp005_preregistration` with `escalation_triggered: true`; no quantum benchmark may run until that preregistration is committed.
- **Ledger and integrity tooling (Python 3.10+ stdlib-only):**
  - `tools/validate_experiments.py` — structural and cross-file ledger validator.
  - `tools/check_scope_drift.py` — pinned anti-narrowing and handoff integrity checker against `scope-baseline.json`.
  - `tools/export_ledger_summary.py` — deterministic, fail-closed JSON ledger summary exporter.
- **Workspace context:** See the [2026-12-28 portfolio bottleneck review](reviews/2026-12-28-portfolio-bottleneck-review.md) and [CANDIDATES.md](CANDIDATES.md).

## Non-goals and standing guardrails

- **No quantum hype or retrofitted goals:** Never rewrite preregistered hypotheses, useful thresholds, frozen evidence hashes, verdicts, or negative outcomes after seeing results.
- **No premature hardware spend:** Do not run cloud GPUs or physical QPUs until cheaper tiers justify a specific, preregistered technical question.
- **No artificial coupling to sibling repos:** Keep `quantum-use` standalone and offline-testable; vendor or generate small public/synthetic benchmark inputs with pinned SHA-256 hashes inside `experiments/<ID>/`.
- **Keep core tooling dependency-free:** Core tools under `tools/` remain pure Python standard library; heavy scientific and quantum dependencies stay isolated in per-experiment `experiments/<ID>/requirements.txt` files.
- **Preserve Git ancestry:** Merge pull requests without squashing away commits referenced by `scope-baseline.json` (`head_commit_at_generation`), so pinned handoff ancestry checks remain valid.

## Compute-tier escalation ladder

Every candidate moves strictly from cheaper to more expensive tiers and stops as soon as a classical baseline or noise floor settles the question:

| Tier | Execution type | Spend limit | Entry requirement | Stop / defer condition |
| --- | --- | --- | --- | --- |
| Tier 0 | Classical benchmark only (local CPU) | `0.00 USD` | Candidate linked to a concrete workspace problem | Strong classical solver (`HiGHS`, `CP-SAT`, tabu search, `PySCF`) already meets project accuracy and latency targets |
| Tier 1 | `ideal simulator` or `noisy simulator` (local CPU) | `0.00 USD` | Preregistered `planned` report committed before code execution | Fails preregistered quality, feasibility, stricter sample-efficiency, or realistic gate-noise thresholds |
| Tier 2 | `classical GPU simulation` (opt-in Colab or local GPU) | Explicit owner-approved CU / time cap | Tier 1 pilot passes or motivates a specific larger statevector/trajectory regime; manual dispatch with secret scan and provenance receipt | GPU-scale simulation fails primary threshold or shows no credible scaling path |
| Tier 3 | `physical QPU` | Explicit owner-approved dollar cap | Tier 1/2 noisy simulation clears thresholds at realistic device error rates, OR a concrete hardware-only question is preregistered | Exceeds cost/queue budget, fails task validity, or shows no project advantage |

## Prioritized development phases

### Phase 1 — Owner review and stacked PR consolidation (owner-gated)

- **Goal:** Establish a human-reviewed baseline on `main` for the existing ledger, `EXP-001`, `EXP-002`, and handoff integrity tooling.
- **Steps:**
  1. Owner reviews the open stacked PRs for `EXP-001`, `EXP-002`, the planning wave, `EXP-003`, and `EXP-004` (Tier-0 classical baseline/preregistration and Tier-1 VQE/noise/QPE results), inspecting the frozen receipts (`results.json` / `tier0_baseline.json`), the `EXP-002` caveats, the `EXP-003` and `EXP-004` defer outcomes, and the updated reports.
  2. Merge with commit history preserved (no history-dropping squash) so `check_scope_drift.py` ancestry verification stays intact.
  3. Only after human review, update `Human review` fields with reviewer name, scope, and revision, and refresh `scope-baseline.json`.
- **Exit gate:** `main` passes CI across all matrix jobs and has explicit human review recorded where reviewed.

### Phase 2 — `EXP-003` (robotics assignment: noisy circuits and `n = 9, 10` extrapolated scaling) — executed, track deferred

- **Outcome:** The first two kill conditions below were met, so the synthetic robotics-assignment track is deferred. The noisy-ratio condition also failed, but it could not have passed: with six assignments at `n = 3`, even a perfect sampler misses `0.50`. Raw feasibility at `p_2q = 1e-4` passed. No GPU or QPU run is justified.
- **Lesson for later phases:** Check that every threshold can be met at every size before preregistering it, and include the strongest cheap classical method from the start.

- **Goal:** Resolve the `continue research` trigger recorded in [`EXP-002`](experiments/EXP-002.md) on local CPU (`0.00 USD`) before considering any GPU or QPU spend.
- **Scope (preregistered in [`experiments/EXP-003.md`](experiments/EXP-003.md)):**
  1. **Part A — Zero-tuning angle extrapolation at `n = 9` (`9! = 362,880`) and `n = 10` (`10! = 3,628,800`):** Freeze two parameter-free angle protocols derived strictly from `EXP-002`'s committed `tuning.json` (`frozen-n8` and OLS `linear-extrap` over `n = 4..8`) at `p = 2, 3`. Evaluate on fresh seeded instances against stricter accounting (no-repeat local search + `p + 1` cost layers), **tabu search** (a stronger classical QAP heuristic), and tuned `HiGHS` / `OR-Tools CP-SAT`.
  2. **Part B — Full-qubit noisy simulation at `n = 3` (10 qubits) and `n = 4` (17 qubits):** Simulate the full gate-by-gate `swap` circuit (with and without `O(n^3)` permutation state preparation) under depolarizing two-qubit error rates (`0`, `1e-4`, `3e-4`, `8e-4`, `2e-3`), single-qubit errors (`p_2q / 10`), and readout bit-flip errors (`0`, `1e-3`). Measure real leakage out of the `n!` permutation subspace and test whether `EXP-002`'s Check 5 survival bound is optimistic or conservative.
  3. **Receipt and tests:** Pin `instances.json`, `results.json`, and `test_exp003.py` in CI using the same immutable-receipt pattern as `EXP-001` and `EXP-002`.
- **Kill / defer switch:** Set the synthetic robotics-QAP track decision to `defer` if no frozen extrapolated configuration keeps the stricter-accounting median ratio `<= 0.50` at both `n = 9` and `n = 10`, or if tabu search eliminates the sample-count gap, or if `p_2q = 1e-4` drives raw feasibility below `50%` or the noisy stricter ratio above `0.50`. Only reopen if real scheduling traces from a workspace project cause `CP-SAT` and `HiGHS` to miss a concrete latency limit.

### Phase 3 — Classical-first electronic-structure pilot (`EXP-004` — executed, track deferred)

- **Outcome:** The preregistered defer switch fired (`worked-no-advantage`, `Project decision: defer`, `Human review: not reviewed`). In the noiseless limit (`p_2q = 0`), `2-UCCGSD` cleared every gate across all 9 frozen Hamiltonians (`0.00 mHa`, `max |<S^2>| <= 3.54e-6`, QWC shots within `1M / 2M / 5M`), whereas `UCCSD` failed 6/9 (`+1.75` to `+10.30 mHa`) and `QNP-HEA` failed 6/9 (`+1.62` to `+23.99 mHa`). Under gate-by-gate local depolarizing noise at `p_2q = 1e-4` (`p_1q = 1e-5`, `p_ro = 1e-3` with exact REM; exact `256 x 256` density matrix on `cas4`, Rao-Blackwellized trajectories on `cas6`/`cas8`), **0/3 ansatze passed on any active space** (`+8.92–14.68 mHa` even for 8-qubit `UCCSD`; `+35.44–1,004.83 mHa` for `2-UCCGSD`; `+37.67–218.86 mHa` for `QNP-HEA`). Exact `PySCF` `CASCI` solved all 9 in `0.272–0.830 s`, analytical Pauli-LCU QPE requires `1.10e7–2.89e8` T gates per single QPE run (`35–51` logical qubits), and bare `[Cu2O2]2+` does not resolve experimental receptor-structure blockers in `regen-workbench` or `reversible-iris-color-change`. No Tier-2 GPU or Tier-3 QPU spend is justified.
- **Goal:** Turn the coarse `regen-workbench` molecular electronic-structure candidate into a concrete, falsifiable active-space benchmark without overclaiming biological or docking relevance.
- **Prerequisite (Tier 0 — completed):**
  1. Frozen the public Cramer (2006) / Yanai (2010) bare `D2h` `[Cu2O2]2+` isomerization path (`f = 0.0` bis-mu-oxo, `f = 0.5` midpoint, `f = 1.0` side-on peroxo; `LANL2DZ` basis/ECP) across `4`, `6`, and `8` spatial active orbitals (`8`, `12`, and `16` qubits) using canonical `MP2` natural orbitals.
  2. Executed classical `PySCF 2.15.1` baselines (`RHF`, broken-symmetry `UHF`, `MP2`, frozen-core `CCSD(T)`, same-Hamiltonian active-space `HF`/`MP2`/`CCSD`/`CCSD(T)`, and exact `CASCI`/`FCI`) and froze all 9 `FCIDUMP` (with Molpro `D2h` orbital irreps) and verified Jordan-Wigner qubit Hamiltonians with pinned SHA-256 hashes in `experiments/EXP-004/tier0_baseline.json`. Active-space `CCSD(T)` misses `1.6 mHa` on 8/9 Hamiltonians vs. the lowest `C1` singlet (`2.85–10.40 mHa`) and 7/9 vs. the same-symmetry `D2h` `Ag` singlet (`4.88–10.40 mHa`), while exact `PySCF` `CASCI` solves all 9 in `< 1 s`; a triplet/non-`Ag` spin-symmetry crossing at `f00 cas8` was also identified and disclosed before VQE preregistration.
- **Quantum experiment ([`EXP-004`](experiments/EXP-004.md) — executed Tier 1, deferred):**
  - Froze and executed ideal and noisy VQE (`UCCSD` and `k=2` `UCCGSD` compiled with Yordanov 2020 `14 + 2|S|` CX double excitations targeting `D2h Ag`, plus Anselmetti 2021 local `QNP-HEA` targeting the lowest `C1` singlet) with tensor-product readout error mitigation, exact full-Hilbert QWC shot counts, and analytical QPE resource estimates into `experiments/EXP-004/results.json`.
- **Kill / defer switch:** Record `worked-no-advantage` (or `failed`/`inconclusive` if invalid) and `defer` if classical `PySCF` `CASCI` solves all 9 frozen active spaces to exact precision in `< 1 s` while no tested VQE ansatz clears all preregistered chemical-accuracy, spin-purity, seed-reliability, and QWC shot-budget thresholds at `p_2q = 0` and `p_2q = 1e-4` (with readout error mitigation) across `cas4`, `cas6`, and `cas8` — and explicitly state that a small model cluster does not resolve receptor-structure blockers in `regen-workbench` or `reversible-iris-color-change`.

### Phase 4 — Real-data combinatorial grounding (`microgrid-mail` and scaled OCE benchmarks) — executed, EXP-005 preregistration drafted (planned)

- **Outcome:** Phase 4 Tier-0 is complete and the preregistered strict gate **escalated** (`escalation_triggered: true`, outcome `bottleneck_requires_exp005_preregistration`), so an `EXP-005` preregistration is required before any quantum execution; no quantum code was run. Exact Python DP matched all four committed upstream `GM2024_Python/*_dp51.xls` references bit-for-bit under `upstream_bug_compat=True` (max SOC diff `2.776e-17`), bug-fixed MILP `upstream_parity` matched DP N=400 within `0.08%`, and all 6 single-microgrid scenarios met the `<= 0.50%` certified gap target within the 60 s budget in both MILP modes (worst `0.085681%`, worst solve `0.233 s`). On the 19-instance / 28-run MMG-UC grid (19 HiGHS + 9 CP-SAT), 12/19 instances met the target under at least one scheduled solver and 7 multi-day instances missed it under every scheduled solver: `M=8/T=72` seeds `0,1,2`, `M=16/T=168` seeds `0,1`, and `M=32/T=168` seeds `0,1`. Worst certified gap was `9.23490%` (CP-SAT `M=8/T=24` seed `1`, covered by HiGHS on the same instance; worst strict-unsolved gap `1.35677%` at `M=32/T=168` seed `1`), worst measured solve time `60.376 s` (`60.934 s` wall, `M=32/T=168` seed `0`, a `0.376 s` HiGHS presolve overrun of its 60 s limit), 12 failing solver runs were recorded (6 latency misses, 3 no-incumbent, 3 certified-gap misses; 7 strict-unsolved and 5 covered by the other solver on the same instance), `M=16/T=168` seed `0` missed on gap (`0.63654%`), `M=16/T=168` seed `1` missed on latency (`0.25511%`), and CP-SAT returned no incumbent at `M=4/T=24` seed `0` and `M=8/T=24` seeds `0` and `2`. Receipt SHA-256 `9dc94e3a45b20d5015701075c002c614f0d3d516da64c4281fabfbf2ea6bad04` (`107,082` bytes, clean tree at `77476cd`, `792.83 s` wall / `730.87 s` CPU); see the [2027-01-01 grounding review](reviews/2027-01-01-microgrid-tier0-grounding.md) (`Human review: not reviewed`).
- **Goal:** Test whether any real discrete optimization problem from the owner's sibling projects actually challenges classical solvers before writing another synthetic QUBO benchmark.
- **Steps (Tier 0, completed 2027-01-01; receipt updated 2027-01-02):**
  1. **`microgrid-mail`:** Port the 24-hour interrupted microgrid BESS/DG/grid dispatch model on public NREL/OpenEI data into a self-contained Python `SciPy HiGHS` MILP and exact DP baseline, recording exact solve time and optimality gap. Measured: the single-microgrid section ran 6 scenarios x 5 solvers in `3.139 s` wall / `2.764 s` CPU, and the coupled MMG-UC sweep ran 28 runs over 19 instances in `789.67 s` wall / `728.10 s` CPU.
  2. **Escalation gate (`EXP-005` candidate):** A coupled extension (coupled multi-microgrid dispatch with binary commitment/minimum-up-down constraints, restored approved formulation) caused classical solvers to miss the precommitted `<= 0.50%` certified gap and `<= 60.0 s` latency targets on seven multi-day instances, so the gate escalated. The next step is to preregister `EXP-005` (encoding, classical baseline, thresholds, cost caps) as `planned` and not execute it until that preregistration is merged. Drafted as `planned` at [`experiments/EXP-005.md`](experiments/EXP-005.md); owner review, merge, and any execution remain pending.
  3. Document the classical benchmark as a review note and keep the candidate row in `CANDIDATES.md` current. Completed: the row now records `EXP-005` as required and is documented in the [2027-01-01 grounding review](reviews/2027-01-01-microgrid-tier0-grounding.md).

### Phase 5 — Ledger, audit, and reproducibility tooling

- **Implemented now:**
  - `tools/export_ledger_summary.py` (+ unit tests): deterministic, pure-stdlib, fail-closed JSON summary of validated experiments, verdicts, decisions, human-review status, candidates, and scope-baseline pins for offline checks or future portfolio hubs.
- **Next concrete tooling milestones (add only when needed by an experiment wave):**
  1. **Opt-in artifact hash verification (`tools/validate_experiments.py --verify-hashes`):** When requested explicitly, resolve relative local artifact paths cited alongside `SHA-256:` digests in executed reports and verify that on-disk bytes match the report claims (fail closed on path traversal or symlinks; keep default validation unchanged).
  2. **Bounded GPU-simulation provenance helper (if Tier 2 is ever triggered):** Add an opt-in receipt schema and check for `classical GPU simulation` runs (recording exact GPU model, driver/CUDA version, CU/wall-clock budget cap, and seed/hash pins) modeled on the fail-closed manual dispatch discipline used elsewhere in the workspace.
  3. **Physical-QPU preflight checklist (if Tier 3 is ever triggered):** Require an owner-signed budget/device entry in the preregistered `planned` report before running any QPU submission, paired with automated calibration-date, shot-count, queue-time, and cost validation already enforced by `tools/validate_experiments.py`.

## How each development wave is verified

1. `python3 tools/validate_experiments.py --root .` exits `0`.
2. `python3 -m unittest discover -s tests -v` passes on Linux and Windows in CI.
3. `python3 tools/export_ledger_summary.py --root .` exits `0` and emits valid canonical JSON matching the ledger.
4. Experiment-specific receipt suites (`experiments/EXP-*/test_exp*.py`) pass with frozen input/output hashes intact.
5. `python3 tools/check_scope_drift.py --root . --strict` exits `0` (and pre-refresh diff against the previous saved commit SHA has zero `FAIL` items unless an intentional checker/validator change was reviewed).
6. `python3 .claude/skills/secrets-guard/scripts/scan_secrets.py --staged` is clean before every commit.
7. Green waves are tagged on their wave branch via `checkpoint_portfolio.py` with `origin/main` untouched.
