# Microgrid Tier-0 classical grounding review — 2027-01-01

## Purpose

Record the Phase 4 Tier-0 classical grounding for the `microgrid-mail` candidate in [CANDIDATES.md](../CANDIDATES.md): a self-contained Python exact dynamic-programming (DP), `SciPy HiGHS` MILP, and `OR-Tools CP-SAT` benchmark on the public NREL/OpenEI interrupted microgrid data and a coupled multi-microgrid unit-commitment (MMG-UC) extension. The question is whether any of these classical formulations misses a concrete latency or optimality target badly enough to justify preregistering an `EXP-005` QUBO/QAOA benchmark.

This is a classical benchmark review, not a quantum experiment. No quantum code was executed, and no cloud or hardware spend was incurred.

## Method

The frozen benchmark lives in `benchmarks/microgrid_tier0/` and is verified by `benchmarks/microgrid_tier0/test_microgrid_tier0.py`. The runner loads `microgrid_data.json` after checking its pinned SHA-256, records the SHA-256 of every frozen source file, executes the single-microgrid section (6 scenarios x 5 solvers), sweeps the preregistered MMG-UC grid (7 grid points, 28 solver runs: 19 HiGHS and 9 CP-SAT), recomputes the escalation gate, and writes a canonical strict-JSON receipt with no overwrite. `--verify-receipt` re-checks an existing receipt against current data/source hashes, frozen config constants, and the recomputed gate.

The recorded run used Python 3.12.16, NumPy 1.26.4, SciPy 1.11.4, and OR-Tools 9.14.6206 with single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `BLIS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`). Host: WSL2 Linux x86_64 with an 11th Gen Intel(R) Core(TM) i9-11980HK @ 2.60GHz and 12 CPUs. Run timestamps: `2027-01-01T16:22:29Z` to `2027-01-01T16:33:25Z`. Total wall time was `655.76 s` and total CPU time `1952.45 s` (single-microgrid section `1.40 s` wall / `1.81 s` CPU; MMG-UC section `654.35 s` wall / `1950.64 s` CPU; marginal cloud cost `0.00 USD`).

## Data and upstream-parity provenance

- Dataset: `microgrid-mail-public-tier0-v1` (`microgrid_data.json`, schema version 1), SHA-256 `2cd3dccdb1f7d607a4f8edf729bf42822880b27162121705366f822a789b6801`, built from public NREL SAM (Phoenix, AZ) and OpenEI residential load profiles and the Apache-2.0 upstream repository `YanbinLin94/An-Imitation-Learning-Method-with-Multi-Virtual-Agents-for-Microgrid-Energy-Optimization` (Lin, Ni, & Tang, IEEE PESGM 2024; Das, 2021).
- Frozen receipt: `benchmarks/microgrid_tier0/results.json`, SHA-256 `b1dee1f0de00f5f39ce0e52cd78313b2da8e3bcd6bccfa94eda4a6adfe5242e5` (65,364 bytes, canonical LF-only JSON).
- Frozen commit: `dc1462d129389fe5d1aa943f49034114738924ae`; `git_uncommitted_changes` was `False` at receipt generation.
- Frozen source hashes:
  - `microgrid_single.py`: `f72d90c1df28f3623d438cc03bfb36f6337668071c2dcebdc4b56532df314cd9`
  - `microgrid_uc.py`: `7a6b47d46795b2493bcd28bb15e74d54042bc7791cb110437c61612d7359a502`
  - `run_microgrid_tier0.py`: `e1ff8ad4ab0b8cd6b5fa56e4ddc7ff1d9705995515cecaedb2c888761e239d6b`
  - `requirements.txt`: `5e798ace42cfec917c228a36dfd4cd408b4a85426453e86926d377eeed20bb86` (same pins as `experiments/EXP-002/requirements.txt`)
- Upstream parity references: the four committed upstream workbooks `GM2024_Python/interrupt10-13_dp51.xls`, `interrupt11-14_dp51.xls`, `interrupt12-15_dp51.xls`, and `interrupt10-15_dp51.xls`. The exact upstream-parity DP (`upstream_bug_compat=True`) reproduces their total costs and SOC trajectories bit-for-bit within `1e-9` (observed cost abs diff `0.0`, max SOC abs diff `<= 2.776e-17`).
- Upstream artifact: the MATLAB `F_costval_DP_FLT.m` islanded-charging recurrence retains a negative export credit during islanded surplus hours even though grid export is zero. `upstream_bug_compat=True` preserves this artifact solely for exact parity with `GM2024_Python/*_dp51.xls` (for example `18.677792` USD for `fault_10_13`). The bug-fixed DP and the MILP `upstream_parity` mode clamp the islanded surplus credit to zero; MILP `upstream_parity` matches bug-fixed DP N=400 within `0.08%` on every scenario.

## Frozen formulations

**Single microgrid.** The 24-hour grid-connected/islanded dispatch model uses public load, renewable, and electricity-price profiles with interruptible fault windows, a battery energy storage system with discrete SOC states, a diesel generator with quadratic fuel cost, and grid import/export. The six scenarios, in receipt order, are `fault_10_13`, `fault_11_14`, `fault_12_15`, `fault_10_15`, `fault_18_21`, and `fault_none`. Each is solved by exact discrete-SOC DP at `N=50` and `N=400` (bug-fixed), DP at `N=50` with `upstream_bug_compat=True`, and SciPy HiGHS MILP with a continuous SOC and a 60-segment convex piecewise-linear tangent lower envelope for the quadratic DG cost in both `upstream_parity` and `engineering_standard` modes (30 s limit each). Reported MILP costs are re-evaluated exactly on the returned schedule.

**Coupled MMG-UC.** Heterogeneous microgrids over `T` hours share a constrained distribution feeder with islanding windows, DG binary commitment, startup/shutdown costs and decisions, minimum up/down times (`3`/`2` hours), ramp limits, battery charge/discharge exclusivity, and islanded spinning reserve. The preregistered sweep grid is `(M, T, seeds, solvers)`: `(1, 24, 0/1/2, HiGHS+CP-SAT)`, `(4, 24, 0/1/2, HiGHS+CP-SAT)`, `(8, 24, 0/1/2, HiGHS+CP-SAT)`, `(16, 24, 0/1/2, HiGHS)`, `(8, 72, 0/1/2, HiGHS)`, `(16, 168, 0/1, HiGHS)`, and `(32, 168, 0/1, HiGHS)`. Both solvers use 12 PWL segments and a 60 s time limit; HiGHS targets `mip_rel_gap=1e-4` and the gate target is a certified `<= 0.50%` gap.

**Implementation deviations from the 2026-12-30 plan sketch (disclosed).**

- Islanded spinning reserve is `0.10` times `max(0, sum_m(load - ren))` during fault hours, and its left-hand side uses DG headroom only (`sum_m(dg_max * u - p_dg)`), since battery output is not committing.
- Generator ranges: per-microgrid load scale `U(0.75, 1.05)`, renewable scale `U(0.75, 1.20)`, BESS capacity `140-200 kWh` (uniform), DG maximum `max(110, 1.2 * peak) + U(0, 15)` kW, and DG ramp `U(35, 50)` kW/h.
- CP-SAT uses a deterministic 8-worker interleaved portfolio (`num_search_workers=8`, `interleave_search=True`, `random_seed=42`, `relative_gap_limit=1e-4`) instead of the single-worker setting in the plan sketch, because single-worker CP-SAT returned `UNKNOWN` at `M >= 4`. HiGHS uses `scipy.optimize.milp`.
- The upstream MATLAB negative-credit artifact above is kept only behind `upstream_bug_compat=True`; all gate decisions use the bug-fixed convention.

## Results

### Single-microgrid costs

| Scenario | DP N=50 bug-fixed | DP N=400 bug-fixed | DP N=50 upstream bug-compat | HiGHS upstream_parity | HiGHS engineering_standard |
| --- | --- | --- | --- | --- | --- |
| fault_10_13 | 22.011819 | 21.636491 | 18.677792 | 21.620057 | 20.781029 |
| fault_11_14 | 22.933057 | 22.652823 | 18.606785 | 22.635284 | 21.827496 |
| fault_12_15 | 23.028009 | 22.908148 | 18.565243 | 22.907562 | 22.142386 |
| fault_10_15 | 24.495549 | 24.242228 | 18.702700 | 24.241290 | 23.291104 |
| fault_18_21 | 18.471904 | 18.462144 | 18.471904 | 18.462148 | 17.987531 |
| fault_none | 18.471904 | 18.462144 | 18.471904 | 18.462148 | 17.881143 |

### Upstream parity

| Scenario | Upstream reference cost | DP bug-compat cost abs diff | Max SOC abs diff | Source XLS |
| --- | --- | --- | --- | --- |
| fault_10_13 | 18.677792 | 0.000e+00 | 2.776e-17 | GM2024_Python/interrupt10-13_dp51.xls |
| fault_11_14 | 18.606785 | 0.000e+00 | 0.000e+00 | GM2024_Python/interrupt11-14_dp51.xls |
| fault_12_15 | 18.565243 | 0.000e+00 | 0.000e+00 | GM2024_Python/interrupt12-15_dp51.xls |
| fault_10_15 | 18.702700 | 0.000e+00 | 1.110e-16 | GM2024_Python/interrupt10-15_dp51.xls |

### Coupled MMG-UC runs

| M | T | Seed | Solver | Status | Optimal | MIP gap % | Exact cost USD | Wall s | Meets target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 24 | 0 | HiGHS | 0 | yes | 0.00000 | 14.430055 | 0.017 | yes |
| 1 | 24 | 0 | CP-SAT | OPTIMAL | yes | 0.00118 | 14.430038 | 3.483 | yes |
| 1 | 24 | 1 | HiGHS | 0 | yes | 0.00000 | 58.081066 | 0.017 | yes |
| 1 | 24 | 1 | CP-SAT | OPTIMAL | yes | 0.00279 | 58.083455 | 4.242 | yes |
| 1 | 24 | 2 | HiGHS | 0 | yes | 0.00000 | 62.116912 | 0.018 | yes |
| 1 | 24 | 2 | CP-SAT | OPTIMAL | yes | 0.00000 | 62.116164 | 3.775 | yes |
| 4 | 24 | 0 | HiGHS | 0 | yes | 0.00000 | 108.293037 | 0.903 | yes |
| 4 | 24 | 0 | CP-SAT | OPTIMAL | yes | 0.00555 | 108.301990 | 10.356 | yes |
| 4 | 24 | 1 | HiGHS | 0 | yes | 0.00000 | 17.890686 | 0.090 | yes |
| 4 | 24 | 1 | CP-SAT | FEASIBLE | no | 0.02354 | 17.896319 | 59.494 | yes |
| 4 | 24 | 2 | HiGHS | 0 | yes | 0.00000 | 99.189256 | 0.122 | yes |
| 4 | 24 | 2 | CP-SAT | OPTIMAL | yes | 0.00772 | 99.197625 | 30.352 | yes |
| 8 | 24 | 0 | HiGHS | 0 | yes | 0.00000 | 81.916240 | 6.152 | yes |
| 8 | 24 | 0 | CP-SAT | FEASIBLE | no | 0.04227 | 81.950564 | 47.442 | yes |
| 8 | 24 | 1 | HiGHS | 0 | yes | 0.00000 | 164.480913 | 0.831 | yes |
| 8 | 24 | 1 | CP-SAT | FEASIBLE | no | 0.01312 | 164.504757 | 48.182 | yes |
| 8 | 24 | 2 | HiGHS | 0 | yes | 0.00089 | 202.061246 | 7.949 | yes |
| 8 | 24 | 2 | CP-SAT | UNKNOWN | no | n/a | n/a | 57.941 | no |
| 8 | 72 | 0 | HiGHS | 1 | no | 1.09636 | 582.536628 | 60.073 | no |
| 8 | 72 | 1 | HiGHS | 0 | yes | 0.00902 | 642.809376 | 29.618 | yes |
| 8 | 72 | 2 | HiGHS | 0 | yes | 0.00880 | 406.978659 | 14.256 | yes |
| 16 | 24 | 0 | HiGHS | 0 | yes | 0.00310 | 349.519421 | 1.138 | yes |
| 16 | 24 | 1 | HiGHS | 0 | yes | 0.00318 | 382.116583 | 12.791 | yes |
| 16 | 24 | 2 | HiGHS | 0 | yes | 0.00905 | 222.440691 | 17.024 | yes |
| 16 | 168 | 0 | HiGHS | 1 | no | 0.04470 | 1994.672522 | 60.252 | yes |
| 16 | 168 | 1 | HiGHS | 1 | no | 0.12988 | 2149.171583 | 60.319 | yes |
| 32 | 168 | 0 | HiGHS | 1 | no | 0.01986 | 5889.121559 | 61.453 | yes |
| 32 | 168 | 1 | HiGHS | 0 | yes | 0.00814 | 5736.366765 | 55.647 | yes |

### Grid summary

All 7 MMG-UC grid points have `robust_failure: false`; 6 of 7 solve every seed (`family_solved_all_seeds: true`). The only family that does not is `M=8, T=72` (HiGHS seeds `0,1,2`), where seed 0 misses the gate at `status=1`, gap `1.09636%` after `60.073 s`, while seeds 1 and 2 reach `0.00902%` and `0.00880%` in `29.618 s` and `14.256 s`. On the `M=8, T=24` CP-SAT row, seed 2 returns `UNKNOWN` at `57.941 s`, while HiGHS solves the same instance to a `0.00089%` gap in `7.949 s`. All 6 single-microgrid scenarios meet the `<= 0.50%` certified gap target in both MILP modes (worst certified gap `0.01371%`). Total wall time `655.76 s`, total CPU time `1952.45 s`, marginal cloud cost `0.00 USD`.

## Gate definition and outcome

The preregistered gate triggers escalation when either (a) a single-microgrid scenario fails to meet the `<= 0.50%` certified MIP gap target in both MILP modes (`upstream_parity` and `engineering_standard`; failing either mode triggers escalation), or (b) a coupled MMG-UC grid point is a robust failure, meaning every preregistered seed of that grid point misses the `<= 0.50%` gap target across every solver tested there (for CP-SAT rows, both HiGHS and CP-SAT miss on every seed; for HiGHS-only rows, HiGHS misses on every seed).

Frozen receipt gate: `escalation_triggered: false`, `outcome: "classically_solved"`, `single_all_meet_target: true`, `robust_failure_grid_points: []`, `strict_unsolved_instances: [{"n_microgrids": 8, "horizon_hours": 72, "seed": 0}]`, and `both_solvers_miss_instances: []`.

Robust-failure aggregation is per grid point, not per instance: the single strict unsolved instance (`M=8, T=72, seed 0`) does not trigger escalation because seeds 1 and 2 of that grid point meet the target, so the grid point is not a robust failure. The CP-SAT `UNKNOWN` at `M=8, T=24, seed 2` is likewise not a both-solver miss because HiGHS solved the same instance to a `0.00089%` gap in `7.949 s` and met the target. Because the classical gate did not trigger, no `EXP-005` is preregistered: Phase 4 only authorizes a quantum QUBO/QAOA comparison if a well-motivated combinatorial extension causes both classical solvers (or the single tested solver on HiGHS-only rows) to miss a concrete latency or optimality target. The `Interrupted microgrid energy dispatch` candidate stays deferred / classically solved in `CANDIDATES.md`.

Reopen condition: revisit only if a scaled real-data extension outside this frozen sweep (for example larger `M`/`T`, tighter horizons/limits, or a scaled `open-construction-equipment` scheduling or nesting suite) makes `HiGHS` and `CP-SAT` miss a concrete latency or optimality target across every preregistered seed, or if the isolated `M=8, T=72, seed 0` exception recurs as a robust grid-point failure.

## Limitations

- The `M=8, T=72, seed 0` HiGHS run ends at `status=1` with a `1.09636%` gap at `60.073 s`, while seeds 1 and 2 solve to `0.00902%` and `0.00880%` in `29.618 s` and `14.256 s`; the single unsolved instance is disclosed rather than hidden by averaging across seeds.
- The `M=8, T=24, seed 2` CP-SAT run returns `UNKNOWN` at `57.941 s`; HiGHS solves that instance to a `0.00089%` gap in `7.949 s`, so the both-solver miss list is empty, but CP-SAT alone is not reliable at that size.
- CP-SAT uses a deterministic 8-worker interleaved portfolio with `random_seed=42` and a `1e-4` relative gap limit; its `FEASIBLE` rows at `M=4 seed 1` (`0.02354%`, `59.494 s`), `M=8 seed 0` (`0.04227%`, `47.442 s`), and `M=8 seed 1` (`0.01312%`, `48.182 s`) meet the `0.50%` gate but are not proven optimal.
- The `M=16` and `M=32` rows are HiGHS-only by the preregistered sweep grid (no CP-SAT cross-check); all timings and gaps come from one host, one thread per BLAS/OpenMP pool, and the frozen seed set, so they are not portable performance guarantees.
- The benchmark is a classical Tier-0 grounding only. It contains no quantum encoding, resource estimate, or advantage claim; the model uses a piecewise-linear DG-cost envelope re-evaluated exactly, and the upstream MATLAB artifact remains only in the explicit `upstream_bug_compat` parity mode.
- `Human review: not reviewed`.

## Attribution and review

Prepared with AI assistance from the frozen receipt `benchmarks/microgrid_tier0/results.json` and the frozen benchmark sources on `2027-01-01`. The classical benchmark was executed locally on CPU with `0.00 USD` marginal cloud cost. No quantum program was executed. `Human review: not reviewed`.
