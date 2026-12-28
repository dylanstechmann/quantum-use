# Quantum Use

A small evidence ledger for quantum-computing experiments across personal projects. It records what was attempted, what ran, whether the result was valid, and whether it improved a project against a classical baseline.

This is an AI-assisted hobby and learning project. Each report should identify agent-assisted work and any human review accurately. Literature reviews and discussions are useful context, but they are not hardware or simulator experiments.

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

### Scope drift check

`scope-baseline.json` records the reviewed state of the ledger's scope documents: experiment reports, preregistered thresholds, verdicts, decisions, artifact hashes, index rows, candidates, test methods, validator diagnostic rules, CI workflow steps, experiment-runner limits, and agent instruction files. Compare a working tree against it with:

```sh
python3 tools/check_scope_drift.py --root .
```

Failures (exit status 1) flag removed baseline files, changed frozen evidence hashes, changed verdicts, decisions, preregistered text, thresholds, or human-review claims, shortened limitations, removed candidates or tests, new test skip markers, removed validator diagnostic rules, disabled or altered CI steps, write permissions, lowered runner limits, a modified checker, or a rewritten history. Every other added or edited file that Git does not ignore is listed for review (exit status 0; `--strict` also fails on review items), including newly added phrases that read like suppression instructions. A `planned` report may record its first executed verdict as a review item, but its hypothesis and thresholds stay pinned. Its unit tests run with `python3 -m unittest discover -s tests`, and the validation workflow runs it on `ubuntu-latest` with Python 3.12.

Before handing the repository to another agent or model, record the full commit SHA (`git rev-parse HEAD`) somewhere outside the repository. Afterwards, run the checker from that commit rather than from the working copy:

```sh
SHA=<full commit SHA recorded before the handoff>
git --no-replace-objects cat-file blob "$SHA:tools/check_scope_drift.py" > /tmp/check_scope_drift.py &&
  python3 -I /tmp/check_scope_drift.py --root . --baseline-ref "$SHA" --strict
```

Use the SHA, not a tag or branch name, because names can be moved. Keep `&&` so that an unreadable commit is an error rather than an empty script that exits 0, and keep `-I` so that a file such as `json.py` in the repository cannot replace the standard library. Read the diff behind every review item. This is still a local check: an agent that controls the whole machine could replace Git or Python, so use a fresh clone elsewhere if that matters.

After an intentional, reviewed scope change, regenerate the baseline with `python3 tools/check_scope_drift.py --root . --write-baseline`; it refuses while failures remain unless `--force` is passed, and `--force` prints what it overrides. Hashes reflect Unix line endings, so run the check from a Unix-line-ending checkout.

## Credentials and attribution

Keep credentials in a local secret store or environment variables. `.gitignore` excludes common quantum-provider credential files, but verify `git status` before committing. Rotate any credential that has been pushed to a remote repository.

Identify whether code, analysis, and interpretation were owner-run, agent-assisted, or otherwise generated. Record human review only after a person has reviewed the specified artifacts.

## Initial state

The [initial inventory](reviews/2026-10-10-initial-inventory.md) found no quantum-computing integrations or simulator/QPU runs in the local project workspace. Candidate ideas are listed separately in [CANDIDATES.md](CANDIDATES.md); they are not experiment results.
