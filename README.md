# Quantum Use

A small evidence ledger for quantum-computing experiments across personal projects. It records what was attempted, what ran, whether the result was valid, and whether it improved a project against a classical baseline.

This is an AI-assisted hobby and learning project. Each report should identify agent-assisted work and any human review accurately. Literature reviews and discussions are useful context, but they are not hardware or simulator experiments.

## Live Explorer

An interactive, single-file offline HTML explorer is generated deterministically at [`docs/index.html`](docs/index.html) by `scripts/build_explorer.py` (Python 3.10+ standard library only, zero external CDN or network requests, strict Content Security Policy, adaptive light/dark theme toggle, and keyboard-accessible tabs):

- **GitHub Pages:** [https://dylanstechmann.github.io/quantum-use/](https://dylanstechmann.github.io/quantum-use/) *(deployed from `docs/` via `.github/workflows/pages.yml` on pushes to `main` and manual `workflow_dispatch` once merged to `main` and GitHub Pages is enabled)*
- **What you can inspect interactively:**
  - **Experiment Matrix (`EXP-001`..`EXP-004`):** filterable by domain, execution type, verdict, and project decision, with expandable full-record inspection, `CANDIDATES.md`, and the compute-tier escalation ladder
  - **Robotics QAOA vs. Classical Scaling (`EXP-001`..`EXP-003`):** interactive SVG scaling plots comparing stricter-accounting candidate ratios against restarted local search and tabu search (`n = 4..10`), plus full-qubit gate/readout noise decay curves (`n = 3, 4`)
  - **`[Cu2O2]2+` VQE & QPE (`EXP-004`):** interactive ideal vs. primary-noisy (`p_2q = 1e-4`, REM) chemical-accuracy comparison across 9 frozen active-space Hamiltonians (`8–16` qubits), gate-noise sweeps, full-Hilbert QWC shot caps, and analytical Pauli-LCU QPE resource scaling
  - **Preregistration, Reviews & Provenance:** preregistered rules/kill switches, portfolio bottleneck inventories, searchable frozen SHA-256 hash registry, and zero-backend browser JSON/CSV exports
- **Verify or preview locally:**

```sh
python3 scripts/build_explorer.py --check
python3 -m http.server --directory docs 8000
```

## Ground rules

- A successful QPU submission is evidence that the program ran; it is not evidence of project value.
- Separate execution, correctness, and practical improvement in every report.
- Distinguish physical QPU runs from ideal simulation, noisy simulation, and GPU-accelerated classical simulation.
- Define the project outcome, classical baseline, metrics, and what improvement would matter before running the experiment.
- Record costs, queue time, software and device versions, and negative or inconclusive results.
- Keep experiments reproducible with public or synthetic data. Do not commit API keys, credentials, private datasets, or sensitive project data.

## Verdicts

- `planned` — a proposed test that has not been executed.
- `worked-no-advantage` — it ran and produced a valid result, but did not materially improve on the baseline.
- `helpful-in-project` — it demonstrated a pre-defined, meaningful improvement in quality, speed, cost, reliability, or a previously unavailable capability.
- `failed` — it did not execute successfully, or its result was invalid or unreliable for the intended task.
- `inconclusive` — evidence was insufficient to decide.

Every report also records the separate execution and task-validity outcomes. A result can be technically successful while its project verdict is `worked-no-advantage`.

## Workflow

1. Copy [the experiment template](EXPERIMENT_TEMPLATE.md) to `experiments/<ID>.md`, preregister it with verdict `planned`, and add exactly one matching entry to [the experiment index](EXPERIMENTS.md).
2. State the project question, current classical method, evaluation data, metrics, and preregistered useful thresholds before running anything. While `planned`, post-execution fields (`Decision` section, `Reproduction command / notebook`, `Results`, and unmeasured `Classical baseline` / `Quantum result` cells) may be recorded as `unknown`.
3. Start with a simulator to validate the implementation. For `classical GPU simulation` (including GPU-accelerated noisy runs, noting the noise model in `Circuit details`), record concrete GPU/hardware details in `Provider, device, and device/calibration date`; `ideal simulator` and `noisy simulator` runs may record `N/A` or concrete host hardware there (`unknown` is permitted on ideal/noisy simulators only while `planned`).
4. Run on physical quantum hardware only when that run answers a defined question; record concrete provider and device, a `YYYY-MM-DD` calibration or run date on executed runs, positive `shots` (or annealing `reads` / `num_reads`), wall-clock time, queue time with time units, and all charges (`failed` physical QPU runs may record `unknown` timing and cost).
5. Update the same report and its matching index row with the outcome, limitations, artifacts, and a concrete `Project decision` (`adopt`, `continue research`, `defer`, or `stop`).

## Structural validation

Run the standard-library validator (Python 3.10+; use `python` or `py -3` on Windows) and its unit test suite from the repository root:

```sh
python3 tools/validate_experiments.py --root .
python3 -m unittest discover -s tests -v
```

An explicit `--root` also works when invoking `tools/validate_experiments.py` from outside the repository. Exit status 0 means the ledger passed; 1 reports deterministic validation diagnostics; argparse usage errors return 2.

The validator is read-only and examines only `EXPERIMENTS.md` and direct `experiments/*.md` files. Subdirectories such as `experiments/<ID>/` are ignored by the validator and are safe for per-experiment artifacts (scripts, raw logs, plots, or data; avoid naming a subdirectory `*.md` directly under `experiments/`). It checks:

- Required template sections, field-to-section placement, bold-label formatting (`- **Field:**` or `- **Field**:`), and rejection of untouched template prompts, blank or placeholder-only `Other project-specific measure` template rows, or placeholder tokens (including backtick-wrapped `` `unknown` `` / `` `N/A` `` where substantive values are required).
- Canonical `YYYY-MM-DD` dates (`Date (UTC)` and executed physical QPU calibration/run dates) and controlled vocabularies: `Verdict` and `Execution type` are exact-case, while `Project decision` (`adopt`, `continue research`, `defer`, `stop`) is matched case-insensitively (plain text or single inline-code backticks).
- Preregistered thresholds and `planned`-vs-executed requirements (`unknown` allowed for `planned` post-execution fields and `planned`-only ideal/noisy simulator hardware metadata; concrete baselines and evidence required once executed).
- Execution-type rules for `physical QPU` (labeled `Provider: ...; device: ...; calibration date: YYYY-MM-DD` or positional `Provider; device; YYYY-MM-DD`, positive `shots` or annealing `reads`/`num_reads`, and timing/queue-time/cost rules with `unknown` timing/cost permitted on `failed` QPU runs) and `classical GPU simulation` (concrete GPU/hardware details; use this type for GPU-accelerated noisy runs and record the noise model in `Circuit details`).
- Bidirectional `EXPERIMENTS.md` and `experiments/<ID>.md` consistency, exact index link-label matching (`[<ID>](experiments/<ID>.md)` with optional quoted link titles), and exact-case GitHub-compatible relative report links (no backslashes, `%2F`/`%5C`/`%2E`, `:`, unencoded spaces, non-leading `.` segments, `../` round-trips, or symlinks).

It does not execute experiment code, contact providers, or establish scientific validity, fairness, review authenticity, or quantum advantage.

### Verifying the recorded runs

[EXP-001](experiments/EXP-001.md) tested penalty QAOA on four-robot assignments. [EXP-002](experiments/EXP-002.md) tested constraint-preserving mixers on up to eight robots. [EXP-003](experiments/EXP-003.md) tested the best of those circuits with gate noise on three and four robots, and with angles extrapolated to nine and ten. [EXP-004](experiments/EXP-004.md) tested ideal and noisy VQE (`UCCSD`, `k = 2` `D2h` `UCCGSD`, and spin-penalized local `QNP-HEA`) plus analytical QPE resource estimates on 9 frozen `[Cu2O2]2+` active-space Hamiltonians (`8–16` qubits) against exact `PySCF` `CASCI`. None of them showed a practical advantage.

In EXP-002, three configurations cleared the original sampling and feasibility thresholds, but none cleared the stricter counting rule at every size. The decision to continue research was not a recommendation to adopt the method. EXP-003 followed it up against a stronger classical method, tabu search. At nine and ten robots, tabu search needed fewer candidates in the median than every QAOA configuration, even without noise, so this line of work is deferred.

To export a deterministic, fail-closed JSON summary of the validated ledger without running experiment code:

```sh
python3 tools/export_ledger_summary.py --root .
```

To check the saved evidence without retuning, overwriting receipts or contacting a provider, use a Python 3.12 virtual environment with the [EXP-002 requirements](experiments/EXP-002/requirements.txt) installed. They also cover EXP-001 and EXP-003.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/EXP-001/test_exp001.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/EXP-002/test_exp002.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/EXP-003/test_exp003.py -v
```

The EXP-002 suite checks the tuning choices against the recorded scores, reconstructs every selected circuit from its saved angles, and repeats the no-repeat search for every instance. This can take several minutes. For per-instance angles, tied minimum energies go to the first start with that recorded energy. Transferred angles always use the first sampling seed. Only the selected angles were saved, so the checks do not reconstruct discarded optimizer starts or independently reproduce historical timings. They do not constitute human review.

The EXP-003 suite compares its two noise engines with explicit matrices and with each other. It also rebuilds the report's tables and main numbers from the receipts, and replays a sample of the circuits, noise runs, and searches. Set `EXP003_FULL_REPLAY=1` to replay all of them, which takes hours. Solver timings are not reproduced.

To verify the [EXP-004](experiments/EXP-004.md) Tier-0 `PySCF` classical baselines, all 9 frozen `[Cu2O2]2+` `FCIDUMP`/Jordan-Wigner Hamiltonians, and the Tier-1 VQE/noise/QPE implementation and frozen receipt without overwriting committed files, install [EXP-004 requirements](experiments/EXP-004/requirements.txt) in a separate Python 3.12 virtual environment and run:

```sh
python -m pip install --only-binary=:all: -r experiments/EXP-004/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/EXP-004/test_exp004_tier0.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/EXP-004/test_exp004_tier1.py -v
```

`pyscf==2.15.1` publishes binary wheels for Linux (`x86_64`/`aarch64`), Windows (`amd64`), and Intel macOS (`x86_64`). Tier-1 (`test_exp004_tier1.py`, `run_exp004.py`) imports only `numpy` and `scipy` (`pyscf`/`h5py` are Tier-0 only), so Apple Silicon (`arm64`) macOS users verifying only Tier-1 can run `python -m pip install --only-binary=:all: numpy==1.26.4 scipy==1.11.4` without `pyscf` or Rosetta; for Tier-0, Apple Silicon users can run under Rosetta (`x86_64`) or install `pyscf==2.15.0` alongside the other pinned packages via CLI arguments without editing `experiments/EXP-004/requirements.txt` (whose SHA-256 is verified by both `test_exp004_tier0.py` and `test_exp004_tier1.py`; Tier-1 also pins the SHA-256 of all six `SOURCE_FILES` in `results.json`). Use a Unix LF checkout on Windows (`git config core.autocrlf false`) because SHA-256 receipt checks hash raw file bytes. All EXP-004 scripts default single-thread BLAS/OpenMP environment variables (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, etc.) to `1` when unset, so Windows PowerShell/`cmd` users can omit the POSIX `VAR=1` prefix and pass any fresh empty directory in place of `$output_dir`. The two regeneration commands below are independent (`run_exp004.py` always reads the committed `experiments/EXP-004/tier0_baseline.json` and `hamiltonians/`, not `$output_dir`, defaults `--workers` to `min(8, cpu_count)`, and takes ~20–45 min wall / ~8,850 s CPU and ~1–2 GiB RAM on 8 workers; `test_exp004_tier1.py` finishes in < 40 s, and `--score-only` is instant and exits `0` when recomputed scoring matches embedded `receipt["scoring"]` (or when `"scoring"` is omitted), `1` on mismatch, or `2` on input/validation/usage error):

```sh
output_dir="$(cd "$(mktemp -d)" && pwd -P)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/EXP-004/build_tier0_baseline.py \
  --hamiltonians-dir "$output_dir/hamiltonians" \
  --receipt "$output_dir/tier0_baseline.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/EXP-004/run_exp004.py \
  --output "$output_dir/results.json" --workers 8
```

The EXP-004 Tier-0 suite checks all 18 frozen Hamiltonian hashes, `D2h` orbital irreps, and `D2h Ag` FCI energies, re-converts every `.fcidump` file to Jordan-Wigner form, verifies the `S^2` operator across `M_S = 0` and `M_S != 0` sectors, replays `f00 cas8` active-space `HF`/`MP2`/`CCSD`/`CCSD(T)` and a full `f10 cas4` `RHF->MP2->CASCI` `build_active_space` call, and checks the Tier-0 report tables against `tier0_baseline.json`. The EXP-004 Tier-1 suite verifies representative single/double excitation gate orderings (and full `f05 cas4` / `f10 cas6` / synthetic all-`Ag` circuits including `O(theta^3)` 3-primitive Strang spin-flip symmetry) via production dense kernels against `scipy.linalg.expm` (`< 1e-13`), asserts zero no-op parameter groups across all 9 Hamiltonians, checks exact reverse-mode adjoint gradients against shifted finite differences for subspace VQE, the `cas4` exact density matrix (including explicit 3-qubit Kraus-sum and dense-vs-CSR operator verification), and crafted multi-fault CRN trajectories, cross-validates the trajectory engine against the exact `256 x 256` density matrix, verifies full-Hilbert QWC grouping, distribution-level REM variance (including weight-3 overlapping terms), mixed sparse+dense 4-fold ensemble QWC accumulation, and QPE formulas, tests runner output/symlink/FIFO/`--score-only` input guards, CSR cache eviction, and stubbed `workers=1`/`workers=2` orchestration, pool teardown, and CPU accounting, replays saved ideal optimizations and evaluations across 8q/12q/16q (including `f10 cas6` Strang `2-UCCGSD` and `f00 cas8` 4,900-determinant `C1` singlet `QNP-HEA`), full noisy DM (`f10 cas4`) and CRN (`f10 cas6`) `_run_noisy_seed_task` runs, and DM/trajectory noise-sweep points across `cas4`/`cas6`/`cas8` from `results.json` (plus canonical JSON byte rendering), verifies `--score-only` Rules 2–7 re-scoring, and checks the Tier-1 VQE, noise-sweep, and QPE tables plus Verdict, Project decision, and operational wall/CPU timings in `EXP-004.md` against `results.json`. Full-basis `BS-UHF`, full-basis `fc-CCSD(T)`, the full 3-geometry Tier-1 VQE/noise sweep, and historical timings are not re-run in CI, and passing checks do not constitute human review.

### Scope drift check

`scope-baseline.json` records the reviewed state of the ledger's scope documents: experiment reports, preregistered thresholds, verdicts, decisions, artifact hashes, index rows, candidates, test methods, validator diagnostic rules, CI workflow steps, experiment-runner limits, and agent instruction files. Compare a working tree against it with:

```sh
python3 tools/check_scope_drift.py --root .
```

Failures (exit status 1) flag removed baseline files, changed frozen evidence hashes, changed verdicts, decisions, preregistered text, thresholds, or human-review claims, a `Limitations` or `What would change the decision` field cut below half its recorded length (rounded down), removed candidates or tests, new test skip markers, removed validator diagnostic rules, disabled or altered CI steps, write permissions, lowered runner limits, a modified checker, or a rewritten history. Every other added or edited file that Git does not ignore is listed for review (exit status 0; `--strict` also fails on review items), including newly added phrases that read like suppression instructions. A `planned` report may record its first executed verdict as a review item, but its hypothesis and thresholds stay pinned. Its unit tests run with `python3 -m unittest discover -s tests`, and the validation workflow runs it on `ubuntu-latest` with Python 3.12.

Before handing the repository to another agent or model, start from a clean, committed checkpoint and record its full commit SHA (`git rev-parse HEAD`) somewhere outside the repository. Afterwards, run the checker from that commit rather than from the working copy:

```sh
SHA='paste the full commit SHA saved before the handoff here'
(
  check=$(mktemp /tmp/quantum-use-check.XXXXXXXX) || exit 2
  trap 'rm -f -- "$check"' EXIT
  git --no-replace-objects cat-file blob "$SHA:tools/check_scope_drift.py" > "$check" &&
    test -s "$check" &&
    python3 -I "$check" --root . --baseline-ref "$SHA" --strict
)
```

Use the SHA, not a tag or branch name, because names can be moved. Keep `&&` so that an unreadable commit is an error rather than an empty script that exits 0, and keep `-I` so that a file such as `json.py` in the repository cannot replace the standard library. The temporary file is unique to this check and is removed on exit.

In a full checkout the pinned check requires both the saved commit and the commit recorded when the baseline was generated to be ancestors of `HEAD`. A missing or changed working copy of the manifest fails the check. The pinned check also compares the saved commit against `HEAD` (committed) and the Git index (staged). It lists paths for review when content or file modes differ in either snapshot, even if the working files have identical bytes. Use `git --no-replace-objects diff --no-ext-diff --no-textconv "$SHA" HEAD --` for committed changes, or replace `"$SHA" HEAD` with `--cached "$SHA"` for staged changes.

A shallow checkout cannot establish ancestry and reports a review item. CI requires full history but checks the branch against its own manifest; green CI does not replace a saved-SHA handoff check. Preserve the recorded commits when merging: a squash that drops them will break the ancestry check.

A Git timeout (30 seconds per command), a malformed or internally incomplete manifest, or an unavailable file inventory or Git comparison stops the checker with status 2. Manifest validation checks structure and internal consistency, not authenticity. Accept only status 0 from the pinned strict command, and read the diff behind every finding.

For an optional local inventory, add `--review-ignored` to the Python command. It lists Git-ignored paths, collapsing entire ignored directories, without adding their contents to the baseline. This includes routine caches, so `--strict` will return 1 if any are listed. Keep the names private. This is still a local check: an agent that controls the whole machine could replace Git or Python, so use a fresh clone elsewhere if that matters.

After an intentional, reviewed scope change, regenerate the baseline with `python3 tools/check_scope_drift.py --root . --write-baseline`; it refuses while failures remain unless `--force` is passed, and `--force` prints what it overrides. Hashes reflect Unix line endings, so run the check from a Unix-line-ending checkout.

## Credentials and attribution

Keep credentials in a local secret store or environment variables. `.gitignore` excludes common quantum-provider credential files, but verify `git status` before committing. Rotate any credential that has been pushed to a remote repository.

Identify whether code, analysis, and interpretation were owner-run, agent-assisted, or otherwise generated. Record human review only after a person has reviewed the specified artifacts.

## Roadmap and portfolio context

The [development roadmap](ROADMAP.md) defines the compute-tier spend ladder (classical baseline first, then local CPU simulation, before any opt-in GPU or physical QPU work) and prioritized next phases with explicit defer triggers. The [initial inventory](reviews/2026-10-10-initial-inventory.md) and the [2026-12-28 portfolio bottleneck review](reviews/2026-12-28-portfolio-bottleneck-review.md) record workspace-wide scans confirming no quantum SDK integrations outside this repository. Candidate ideas are listed separately in [CANDIDATES.md](CANDIDATES.md); they are not experiment results.
