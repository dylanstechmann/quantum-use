# Portfolio bottleneck and quantum-candidate review — 2026-12-28

## Purpose

Update the [2026-10-10 initial inventory](2026-10-10-initial-inventory.md) after two executed CPU-simulator experiments (`EXP-001` and `EXP-002`) and substantial growth across the local shared project workspace. The goal is to ground further development of `quantum-use` in actual computational bottlenecks across the owner's personal hobby and learning repositories rather than speculative quantum demos.

This review is a workspace inspection and planning document, not a quantum experiment, not scientific proof, and not an endorsement of any hardware spend.

## Method

Direct read-only inspection of the repositories under `/workspace`, plus a targeted source scan across Python, JavaScript, TypeScript, TOML, and requirements files for quantum SDKs, quantum runtimes, quantum-chemistry packages, and discrete optimization libraries (`qiskit`, `pennylane`, `pyscf`, `cudaq`, `dwave`, `braket`, `qbraid`, `cirq`, `qubo`, `qaoa`, `vqe`, `openfermion`, `ortools`, `scipy.optimize.milp`).

## Findings

### 1. Quantum SDK and execution footprint

- No sibling repository outside `quantum-use` integrates a quantum SDK, quantum simulator, or QPU provider.
- The local container CPU environment has `numpy` and `scipy` installed globally; experiment-specific dependencies (`ortools`, and any future `qiskit-aer` or `pyscf`) belong inside isolated per-experiment virtual environments pinned by `experiments/<ID>/requirements.txt`.
- Manual cloud GPU dispatch tooling exists in sibling repositories (for example, `regen-workbench`'s opt-in Colab ADC wrapper with explicit budget caps and provenance receipts), establishing a safe reference pattern if `quantum-use` ever advances a preregistered experiment to `classical GPU simulation`. No GPU or QPU budget has been spent for `quantum-use`.

### 2. Repositories with plausible future quantum-benchmark tracks

| Repository / track | Underlying computational problem | Current classical method in repo | Why it stays candidate-only or what gates it |
| --- | --- | --- | --- |
| `robotics-assignment-qubo` (`quantum-use`) | Coupled n-robot to n-task quadratic assignment (QAP) | Tuned `OR-Tools CP-SAT`, `SciPy HiGHS` MILP, enumeration, restarted swap local search | `EXP-001` and `EXP-002` both returned `worked-no-advantage`. `EXP-002` met its preregistered rule for `continue research` but failed stricter counting at `n = 4..7` and showed tight gate-error sensitivity. Next gate is `EXP-003` (`planned`): full-qubit noisy circuit simulation at `n = 3, 4` plus zero-tuning extrapolated angles at `n = 9, 10` under stricter accounting and a stronger classical tabu-search heuristic before any GPU or QPU spend. |
| `regen-workbench` and `reversible-iris-color-change` | Molecular modeling, docking, conformers, and small-molecule/metalloenzyme active-site chemistry | `RDKit` conformers, local `AutoDock Vina` / optional `GNINA` CNN rescoring, bounded `Boltz-2` / `OpenFold3` structure models, Radau ODE PK/optics | Neither repo currently has an experimental human tyrosinase (`TYR`) crystal structure (`AF-P14679-F1` is predicted only), and BACE1/BACE2 native docking remains blocked by structural completeness gaps. Quantum chemistry cannot improve docking or drug ranking today. A future `EXP-004` must therefore be a scoped, self-contained public active-space benchmark (such as a model binuclear copper-dioxygen `[Cu2O2]^2+` isomerization analogous to the TYR/TYRP1 dicopper center, or a small phenolic ester hydrolysis barrier) gated first by classical `PySCF` (`HF`/`CCSD(T)`/`CASCI`) baselines. |
| `microgrid-mail` | 24-hour grid-connected / islanded microgrid energy dispatch (BESS, diesel generator, renewables, load) with discrete SOC levels | Dynamic programming (MATLAB) generating expert trajectories for multi-virtual-agent imitation learning | Only sibling repository currently solving a discrete dynamic-optimization problem on public NREL/OpenEI data. Single-microgrid 24-hour DP is classically tractable; a Tier-0 Python `SciPy HiGHS` MILP / DP baseline is required first, and a quantum encoding (`EXP-005` candidate) is only justified if a coupled multi-microgrid or unit-commitment extension stresses classical MILP. |
| `open-construction-equipment` | Multi-site workshop scheduling (`fab_schedule.py`, `workshop_gantt_v1.py`), parking-tower dispatch (`mpg_dispatch_queue.py`), shipyard block schedules, and 2D rectangular plate nesting (`plate_nesting.py`) | Pure-stdlib deterministic priority rules, exact BFS sliding puzzle, and guillotine nesting heuristic | Current fixtures are small synthetic models (up to nine sites, ten increment parts, five to seven stalls) that run in milliseconds with no demonstrated classical solver latency bottleneck. Deferred until a scaled instance suite challenges `OR-Tools CP-SAT` or `HiGHS`. |

### 3. Repositories explicitly classified as non-quantum today

The following workspace repositories have no justified quantum-computing bottleneck; simpler classical algorithms, physics solvers, or data/evidence audits address their real problems directly:

- **`humanoid-robotics`**: Whole-body control uses deterministic C-BLAS 71-DOF / 416-muscle FISTA quadratic programming (`workbench_reach_qp.py`, `stand_balance_qp.py`, `bimanual_tote_qp.py`) inside MuJoCo rollouts. Continuous convex QPs are solved quickly and deterministically classically and are not a QUBO/QAOA candidate.
- **`geroscience-compound-atlas`**: Uses RDKit descriptors, frozen Murcko scaffold splits, Logistic Regression / HistGradientBoosting, and a genetic algorithm. Its active bottleneck is citation and evidence-table verification, not quantum computation.
- **`aerial-workload-study`, `habitat-resource-sandbox`, `rural-florida-agriculture`, `bioprinting-workbench`, `living-settlement-sim`**: Pure-stdlib deterministic bookkeeping, ODE/diffusion reference models, or interactive 3D simulators without an intractable combinatorial or electronic-structure subproblem.
- **`artificial-womb-models`, `base-editing-hub`, `anagen`, `uniStemCourseSimulators`, `follow-me-drone-agent`, `roboticThingAvoidance`, `machine-cad-agent`, `diaper-changing-machines`, `dog-walk-potty-machines`**: Domain modeling, genome-editing audits, CAD/control prototypes, and educational simulators whose bottlenecks are data curation, physics/biology fidelity, and human review rather than quantum speedups.

## Conclusions for `quantum-use`

1. Keep the repository focused as a small, falsification-first evidence ledger. Most personal projects in the workspace do not need quantum computing, and recording that honestly prevents artificial benchmarks.
2. Execute the preregistered `EXP-003` noisy-simulator and extrapolated-angle check on `robotics-assignment-qubo` before deciding whether to defer the QAOA assignment track.
3. Require a Tier-0 classical baseline (`PySCF` for active-space chemistry; Python `HiGHS`/`CP-SAT` for microgrid or construction scheduling) before promoting any new candidate to a quantum experiment.
4. Publish deterministic machine-readable ledger summaries (`tools/export_ledger_summary.py`) so future portfolio checks can read `quantum-use` status without coupling to volatile prose.

## Attribution and review

Prepared with AI assistance from read-only inspection of the local workspace on `2026-12-28`. No quantum program or classical benchmark was executed as part of this review, and no independent human technical review is recorded (`Human review: not reviewed`).
