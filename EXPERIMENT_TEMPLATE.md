# Experiment report template

Copy this file to `experiments/<ID>.md` for each planned or completed simulator or QPU attempt. Preregister with verdict `planned` before execution, then update this same report and its matching row in [EXPERIMENTS.md](EXPERIMENTS.md) after the run. Delete this instruction and replace every prompt sentence (untouched template prompts fail validation), keep every labeled field in its section, use `YYYY-MM-DD` dates, and preserve unavailable post-execution values as `unknown` instead of guessing. Both `- **Field:** value` and `- **Field**: value` bold-label styles and plain or single-backtick vocabulary tokens are accepted (`Verdict` and `Execution type` are exact-case; `Project decision` is case-insensitive).

## Record

- **ID:**
- **Date (UTC):** YYYY-MM-DD
- **Project:**
- **Project revision / commit:**
- **Owner or agent contributors:**
- **Human review:** `not reviewed` or name, scope, and reviewed revision
- **Verdict:** `planned` / `worked-no-advantage` / `helpful-in-project` / `failed` / `inconclusive`

## Project question and hypothesis

- **Project task:**
- **Current classical method:**
- **Hypothesis:** What specific capability might the quantum approach add?
- **Success threshold:** What measurable change would be useful to the project?
- **Why quantum is a candidate:**

## Method and execution

- **Algorithm / model:**
- **Execution type:** `ideal simulator` / `noisy simulator` / `classical GPU simulation` / `physical QPU`
- **Framework and version:**
- **Provider, device, and device/calibration date:**
- **Problem size:** Include qubits, variables, constraints, active space, or other relevant dimensions.
- **Circuit details:** Depth, gates, shots (or annealing reads/num_reads), and compilation/transpilation details, as applicable.
- **Input and evaluation data:** Identify public or synthetic sources and immutable versions/hashes. Do not include sensitive data.
- **Reproduction command / notebook:**

Metadata rules by execution type and verdict:

- **Physical QPU:** Use semicolon-separated `Provider: <name>; device: <name>; calibration date: <YYYY-MM-DD>` (or `run date: <YYYY-MM-DD>`) or unlabeled values in that same order (`Provider; device; YYYY-MM-DD`). Provider and device must be concrete (not `unknown` or `N/A`); executed runs (`verdict != "planned"`) also require a concrete `YYYY-MM-DD` calibration or run date. Record a positive shot count (`shots`) or annealing read count (`reads` / `num_reads`) in `Circuit details`. Executed runs other than `failed` must record wall-clock time, queue time with time units, and compute/provider cost; `failed` physical QPU runs may record `unknown` timing and cost.
- **Classical GPU simulation:** Record concrete GPU/hardware details in `Provider, device, and device/calibration date` (for example `Local workstation; NVIDIA RTX 4090 (24 GB); N/A`, `Google Colab; NVIDIA A100-SXM4-80GB; calibration date: N/A`, or `Provider: Local; device: NVIDIA A100 80GB; calibration date: N/A`; not `unknown` or `N/A`). Use `classical GPU simulation` for GPU-accelerated noisy runs as well, and document the noise model in `Circuit details`.
- **Ideal or noisy simulator:** May mark `Provider, device, and device/calibration date` as `N/A` or record the host classical hardware (`unknown` is accepted only while `planned`; executed runs must record `N/A` or concrete host hardware).
- **Preregistration (`planned`):** `Reproduction command / notebook`, unmeasured `Classical baseline` and `Quantum result` table cells, `Results` fields, and `Decision` fields may be `unknown` before execution. Project question, hypothesis, success threshold, preregistered useful thresholds, algorithm/model, and execution type are still required.
- **`failed` and `inconclusive` runs:** `Execution outcome`, `Limitations`, `Reproduction command / notebook`, `Classical baseline`, and `Decision` fields must be populated; `Task-validity outcome`, `Comparison outcome`, `Artifacts`, and non-QPU-timing `Quantum result` cells may be `unknown`.

## Baseline and measurements

Run the same problem and evaluation criteria with a strong practical classical baseline. Record its implementation, version, hardware, and tuning budget. `Useful threshold` must always be preregistered (never `unknown`); `Classical baseline` may be `unknown` while `planned` and must be populated once executed. Remove the optional `Other project-specific measure` row if unused rather than leaving it blank or filled with placeholder tokens (`—`, `N/A`, `TBD`, `-`). Escape literal pipes inside table cells (for example Dirac notation `\|0\rangle` or `\langle \psi \| H \| \psi \rangle`).

| Metric | Quantum result | Classical baseline | Useful threshold | Notes / uncertainty |
| --- | --- | --- | --- | --- |
| Task quality / validity | | | | |
| Wall-clock time (include queue time) | | | | |
| Compute or provider cost | | | | |
| Reliability / run-to-run variation | | | | |
| Other project-specific measure | | | | |

## Results

- **Execution outcome:** Did the job complete? What evidence supports this?
- **Task-validity outcome:** Was the answer correct and useful for the intended task?
- **Comparison outcome:** Did the quantum approach meet the pre-stated threshold against the baseline?
- **Artifacts:** Link code, raw results, plots, logs, and relevant project issue/PR/commit.
- **Limitations:** Include simulator assumptions, hardware noise, missing baselines, data limitations, and reproducibility gaps.

`Artifacts` (and other prose/command fields such as `Reproduction command / notebook`) may be written inline, as indented sub-bullets, or as indented fenced code blocks (indent at least 2 spaces under the field or sub-bullet; column-0 code fences close the field). Per-experiment scripts, raw logs, plots, and data may be stored under `experiments/<ID>/` (the validator inspects only direct `experiments/*.md` files, so `experiments/<ID>/` subdirectories are safe).

## Decision

- **Project decision:** `adopt` / `continue research` / `defer` / `stop` (or `unknown` while `planned`)
- **Reason:**
- **What would change the decision:** State a concrete technical or project trigger.
- **Next step and owner:**
