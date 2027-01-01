# Microgrid Tier-0 classical grounding review — 2027-01-01

## Purpose

Record the Phase 4 Tier-0 classical grounding for the `microgrid-mail` candidate in [CANDIDATES.md](../CANDIDATES.md): a self-contained Python exact dynamic-programming (DP), `SciPy HiGHS` MILP, and `OR-Tools CP-SAT` benchmark on the public NREL/OpenEI interrupted microgrid data and a coupled multi-microgrid unit-commitment (MMG-UC) extension. The question is whether any of these classical formulations misses a concrete latency or optimality target badly enough to justify preregistering an `EXP-005` QUBO/QAOA benchmark.

This is a classical benchmark review, not a quantum experiment. No quantum code was executed, and no cloud or hardware spend was incurred.

## Method

The frozen benchmark lives in `benchmarks/microgrid_tier0/` and is verified by `benchmarks/microgrid_tier0/test_microgrid_tier0.py`. The runner loads `microgrid_data.json` after checking its pinned SHA-256, records the SHA-256 of every frozen source file, executes the single-microgrid section (6 scenarios x 5 solvers = 30 solver runs), sweeps the preregistered MMG-UC grid (7 grid points, 19 instances, 28 solver runs: 19 HiGHS and 9 CP-SAT), recomputes the escalation gate, and writes a canonical strict-JSON receipt with no overwrite. `--verify-receipt` re-checks an existing receipt against current data/source hashes, frozen config constants, and the recomputed gate.

The recorded run used Python 3.12.16, NumPy 1.26.4, SciPy 1.11.4, and OR-Tools 9.14.6206 with single-threaded BLAS/OpenMP (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `BLIS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`). Host: WSL2 Linux x86_64 with an 11th Gen Intel(R) Core(TM) i9-11980HK @ 2.60GHz and 12 CPUs. The receipt was generated on a clean tree at commit `265b2b79368b7686bcf5321acfa8d819a2b72cf6`; `git_uncommitted_changes` is `false`. Run timestamps: `2027-01-01T21:17:38Z` to `2027-01-01T21:32:44Z`. Total wall time was `905.92 s` and total CPU time `871.14 s` (single-microgrid section `1.497 s` wall / `1.483 s` CPU; MMG-UC section `904.41 s` wall / `869.65 s` CPU; marginal cloud cost `0.00 USD`).

The receipt was regenerated at `265b2b7` after the gate-reason fix that makes the failure list report every failing solver run instead of only the strict-unsolved subset. It supersedes the earlier clean-tree receipt `0e3465a2…` generated at `0490d16`, whose reason string and per-run timings differ; the gate conclusion is unchanged.

## Data and upstream-parity provenance

- Dataset: `microgrid-mail-public-tier0-v1` (`microgrid_data.json`, schema version 1), SHA-256 `2cd3dccdb1f7d607a4f8edf729bf42822880b27162121705366f822a789b6801`, built from public NREL SAM (Phoenix, AZ) and OpenEI residential load profiles and the Apache-2.0 upstream repository `YanbinLin94/An-Imitation-Learning-Method-with-Multi-Virtual-Agents-for-Microgrid-Energy-Optimization` (Lin, Ni, & Tang, IEEE PESGM 2024; Das, 2021).
- Frozen receipt: `benchmarks/microgrid_tier0/results.json`, SHA-256 `dcb862ce919e8d4080e95c55db0a8f28154ff89593d928c007dd8f6d512f7f0d` (107,256 bytes, canonical LF-only JSON). It supersedes the pre-reason-fix receipt (`0e3465a2…`, `107,411` bytes, `0490d16`), which reported the same gate outcome with a shorter failure list and is no longer verified.
- Frozen commit: `265b2b79368b7686bcf5321acfa8d819a2b72cf6`; `git_uncommitted_changes` was `False` at receipt generation.
- Frozen source hashes:
  - `microgrid_single.py`: `8cadf94431e500360b525f545371bb6ca2ac77a5bbcb469afd3aaa4462a3af13`
  - `microgrid_uc.py`: `3f14c5ed23b163bd1f9dfc65c1ad5f9c067c56bcf834536ec76168ac2af8e6cb`
  - `run_microgrid_tier0.py`: `183e28a0356c3cf2c4a2d4126b7b6ccf573a810b8460bb4b6c2e139586d92809`
  - `requirements.txt`: `5e798ace42cfec917c228a36dfd4cd408b4a85426453e86926d377eeed20bb86` (same pins as `experiments/EXP-002/requirements.txt`)
- Upstream parity references: the four committed upstream workbooks `GM2024_Python/interrupt10-13_dp51.xls`, `interrupt11-14_dp51.xls`, `interrupt12-15_dp51.xls`, and `interrupt10-15_dp51.xls`. The exact upstream-parity DP (`upstream_bug_compat=True`) reproduces their total costs and SOC trajectories within `1e-9` (observed cost abs diff `0.0`, max SOC abs diff `<= 2.776e-17`).
- `fault_18_21` and `fault_none` have no committed upstream workbook, so upstream parity is not evaluated for them. They are not discarded or down-weighted: both remain in the six-scenario gate and are solved by all five solvers, but their MILP modes are certified against DP and the dual bound instead of an XLS reference.
- Upstream artifact: the MATLAB `F_costval_DP_FLT.m` islanded-charging recurrence retains a negative export credit during islanded surplus hours even though grid export is zero. `upstream_bug_compat=True` preserves this artifact solely for exact parity with `GM2024_Python/*_dp51.xls` (for example `18.677792` USD for `fault_10_13`). The bug-fixed DP and the MILP `upstream_parity` mode clamp the islanded surplus credit to zero; MILP `upstream_parity` matches bug-fixed DP N=400 within `0.08%` on every scenario.

## Frozen formulations

**Single microgrid.** The 24-hour grid-connected/islanded dispatch model uses public load, renewable, and electricity-price profiles with interruptible fault windows, a battery energy storage system with discrete SOC states, a diesel generator with quadratic fuel cost (`0.0009 * p^2 + 0.0213 * p + 1.1` USD/h, `30-100` kW), and grid import/export. The six scenarios, in receipt order, are `fault_10_13`, `fault_11_14`, `fault_12_15`, `fault_10_15`, `fault_18_21`, and `fault_none`. Each is solved by exact discrete-SOC DP at `N=50` and `N=400` (bug-fixed), DP at `N=50` with `upstream_bug_compat=True`, and SciPy HiGHS MILP with a continuous SOC and a **24-segment** convex piecewise-linear tangent lower envelope for the quadratic DG cost in both `upstream_parity` and `engineering_standard` modes (60 s limit each). Reported MILP costs are re-evaluated exactly on the returned schedule.

**Coupled MMG-UC (restored approved formulation).** Heterogeneous microgrids over `T` hours share a constrained distribution feeder with islanding windows, DG binary commitment, startup/shutdown costs and decisions, minimum up/down times, ramp limits, battery charge/discharge exclusivity, and islanded spinning reserve. The preregistered sweep grid is `(M, T, seeds, solvers)`: `(1, 24, 0/1/2, HiGHS+CP-SAT)`, `(4, 24, 0/1/2, HiGHS+CP-SAT)`, `(8, 24, 0/1/2, HiGHS+CP-SAT)`, `(16, 24, 0/1/2, HiGHS)`, `(8, 72, 0/1/2, HiGHS)`, `(16, 168, 0/1, HiGHS)`, and `(32, 168, 0/1, HiGHS)` — 19 instances and 28 runs.

Restored generator, cost, and unit-commitment parameters (drawn once per instance and seed):

- Load scale `U(0.80, 1.25)`; renewable (PV/wind) scale `U(0.75, 1.25)`.
- BESS usable capacity `U(120, 200)` kWh; power rating `pmax_batt = 0.18 * es`; `eta_ch = eta_dis = 0.9`; initial SOC `U(0.40, 0.60)`, terminal SOC `>= 0.20`, `soc_min = 0.10`, `soc_max = 0.90`.
- DG minimum output `U(25, 35)` kW and maximum output `U(85, 115)` kW; startup cost `U(4.0, 8.0)` USD; shutdown cost `U(1.5, 3.0)` USD; ramp limit fixed at `35` kW/h; minimum up-time `3` h and minimum down-time `2` h.
- Quadratic DG fuel cost with binary commitment, startup and shutdown binaries, ramp constraints, and minimum up/down constraints over the whole horizon.

Definitions where the plan sketch was ambiguous, fixed before the run:

- **Per-day peak hours.** With aggregate positive net load `N_t = sum_m max(0, load_{m,t} - ren_{m,t})`, a grid-connected hour of day `d` is a peak hour iff `N_t >= 0.80 * max_{t in day d, not in fault} N_t`. The threshold is per calendar day, so every non-fault day of a multi-day horizon contains at least its own peak.
- **Feeder capacity.** `F_cap(t) = 0` during islanding (fault) hours; `F_cap(t) = 0.55 * sum_m peak_net_load_m` during peak hours, with `peak_net_load_m = max_{t not in fault} max(0, load_{m,t} - ren_{m,t})`; all other hours use `1.00 * sum_m peak_net_load_m`, which never binds on net flow. The 0.55 squeeze is applied only to peak hours and is never relaxed.
- **Islanded spinning reserve.** During fault hours, `sum_m (dg_max_m * u_{m,t} - p_dg_{m,t}) + sum_m p_dis_avail_{m,t} >= 0.15 * sum_m load_{m,t}`, where battery availability is `p_dis_avail_{m,t} = min(max(0, pmax_batt_m - p_dis_{m,t}), max(0, soc_{m,t} - soc_min) * es_m * eta_dis)`. It is net of the concurrent discharge already serving load and capped by one hour of stored energy above `soc_min`; the MILP bounds it by both terms so it can never overstate availability or double-count discharge. The requirement is rounded up (`ceil`) to the 0.1 kW power grid so continuous HiGHS, integer CP-SAT, and the verifier all apply the same conservative value.

**Solver settings actually used.**

- HiGHS via `scipy.optimize.milp`: `time_limit = 60 s`, `mip_rel_gap = 1e-4`, `presolve = True`, `random_seed = 0`, `threads = 1`. Caveat: SciPy 1.11.4 documents only `disp`, `presolve`, `time_limit`, `node_limit`, and `mip_rel_gap`, and forwards other option keys (including `threads`) to HiGHS with a `RuntimeWarning`; the receipt records the requested options, and the process-level BLAS/OpenMP variables are pinned to one thread, but SciPy does not itself guarantee that forwarded HiGHS threading keys are honoured. HiGHS presolve is not interruptible by `time_limit`, so a large instance can overrun 60 s before branching starts (see Limitations).
- CP-SAT: one search worker (`num_search_workers = 1`, no interleaving), `random_seed = 42`, `relative_gap_limit = 1e-4`, and `0.1 kW` integer power resolution.
- CP-SAT objective unit (declared deviation): the approved plan asked for a `0.001 USD` (millidollar) objective. At that unit the `0.056-0.093 USD/kWh` tariff coefficients are only `5-10 md` per `0.1 kWh` decision unit, so integer rounding reaches `0.5 md`, up to `10%` relative error per coefficient — larger than the `0.50%` gate and enough to push the model bound off the exact optimum. The model is therefore solved in `1e-9 USD` units, the coarsest unit that keeps every coefficient exact given 7-decimal prices plus the `0.90` feed-in factor. Every CP-SAT record and the receipt config declare `objective_unit_usd = 1e-9`, `approved_cost_unit_usd = 1e-3`, the rationale, and the resulting quantization (`tariff_quantization`); nothing claims the finer unit was the approved one. This is a disclosed limitation of the run, not a silent substitution.
- Certified gap versus raw solver gap: the gate uses the **certified nonlinear gap**, `100 * max(0, exact_nonlinear_incumbent_cost - solver_dual_or_best_bound) / |exact_nonlinear_incumbent_cost|`, evaluated after re-costing the returned schedule exactly. The raw relative MIP gap (`solver_mip_gap_pct`) is recorded but never decides the gate, because it is measured against the piecewise-linear MILP objective and HiGHS/CP-SAT bounds are not directly comparable to the nonlinear cost. For example, `M=16, T=168, seed 1` reports a raw gap of `3.91092%` but a certified gap of `3.92398%`; `M=4, T=24, seed 0` reports raw `0.16212%` and certified `0.17440%`; `M=32, T=168, seed 1` returned no incumbent, so both values are `null`. Certification fails closed: a missing, non-finite, or above-incumbent bound yields `certified_nonlinear_gap_pct = null` and therefore a failed gap criterion; the incumbent is never substituted for a missing bound.

**Piecewise-linear DG cost (both models).** The quadratic fuel term is replaced by `24` tangent (supporting-hyperplane) cuts over the DG operating range. With `h = (max_dg - min_dg) / 24`, the analytic worst-case underestimate is `a * h^2 / 4` per generator-hour: `0.0019140625 USD/h` (a 24-hour bound of `0.0459375 USD`) for the single-microgrid `engineering_standard` range `30-100 kW`, `0.0031640625 USD/h` (`0.0759375 USD`) for the `upstream_parity` range `30-120 kW`, and a range-dependent bound for each MMG-UC instance. Every objective is re-evaluated exactly on the returned schedule, so the reported cost is the true nonlinear cost and the gap is the true distance to the reported bound.

The earlier plan sketch's `< 5e-5 USD/hr` envelope claim is **retracted**: it is not attainable with 24 tangent cuts, and even 60 cuts give about `5.1e-4 USD/h`. The measured envelope error is reported next to the corrected analytic bound instead of the unattainable target.

**Disclosed implementation additions and limitations.**

- Tie flow limit `TIE_LIMIT_KW = 150` per microgrid, a physical interconnection rating subordinate to the system feeder cap.
- Feed-in tariff `FEED_IN_TARIFF_RATIO = 0.90` of the import price for exports, so export cannot be an arbitrage source.
- Renewable curtailment variable `p_curt >= 0` (bounded by renewable output plus DG capacity plus the tie limit), so islanded surplus hours stay feasible.
- Per-day load factor `U(0.93, 1.07)`, per-day renewable factor `U(0.75, 1.15)`, per-hour load jitter `U(0.97, 1.03)`, and a per-microgrid whole-day `-1/0/+1` hour `np.roll` shift; profiles rounded to `0.1 kW` so continuous HiGHS and integer CP-SAT see identical data.
- Islanding windows: even day indices, 0-based hours `9..12` and `17..18`; odd day indices, 0-based hours `14..17`.
- An earlier, tighter `10 s / 0.10%` candidate tier was considered but **not adopted**; it was never part of the approved protocol, and this receipt is scored only against the pre-committed `60 s / 0.50%` criterion. No result here should be read as meeting a `10 s / 0.10%` target.
- The `M=16` and `M=32` rows are HiGHS-only by the preregistered sweep grid; there is no CP-SAT cross-check at those sizes.

## Results

### Single-microgrid costs

| Scenario | DP N=50 bug-fixed | DP N=400 bug-fixed | DP N=50 upstream bug-compat | HiGHS upstream_parity | HiGHS engineering_standard |
| --- | --- | --- | --- | --- | --- |
| fault_10_13 | 22.011819 | 21.636491 | 18.677792 | 21.620131 | 20.781812 |
| fault_11_14 | 22.933057 | 22.652823 | 18.606785 | 22.640863 | 21.828690 |
| fault_12_15 | 23.028009 | 22.908148 | 18.565243 | 22.919095 | 22.143579 |
| fault_10_15 | 24.495549 | 24.242228 | 18.702700 | 24.241327 | 23.291887 |
| fault_18_21 | 18.471904 | 18.462144 | 18.471904 | 18.464186 | 17.989417 |
| fault_none | 18.471904 | 18.462144 | 18.471904 | 18.464186 | 17.882336 |

All 6 scenarios meet the gate in both MILP modes. Worst single certified gap `0.085681%` (both `fault_18_21` and `fault_none`, `upstream_parity`); worst single MILP solve time `0.137 s` wall `0.139 s` (`fault_11_14`, `upstream_parity`).

### Upstream parity

| Scenario | Upstream reference cost | DP bug-compat cost abs diff | Max SOC abs diff | Source XLS |
| --- | --- | --- | --- | --- |
| fault_10_13 | 18.677792 | 0.000e+00 | 2.776e-17 | GM2024_Python/interrupt10-13_dp51.xls |
| fault_11_14 | 18.606785 | 0.000e+00 | 0.000e+00 | GM2024_Python/interrupt11-14_dp51.xls |
| fault_12_15 | 18.565243 | 0.000e+00 | 0.000e+00 | GM2024_Python/interrupt12-15_dp51.xls |
| fault_10_15 | 18.702700 | 0.000e+00 | 1.110e-16 | GM2024_Python/interrupt10-15_dp51.xls |

### Coupled MMG-UC runs (19 instances, 28 solver runs)

| M | T | Seed | Solver | Status | Optimal | Raw MIP gap % | Certified gap % | Exact cost USD | Solve s | Wall s | Meets target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 24 | 0 | CP-SAT | OPTIMAL | yes | 0.00937 | 0.05712 | 20.974625 | 0.382 | 0.399 | yes |
| 1 | 24 | 0 | HiGHS | OPTIMAL | yes | 0.00000 | 0.04861 | 20.972597 | 0.030 | 0.034 | yes |
| 1 | 24 | 1 | CP-SAT | OPTIMAL | yes | 0.00348 | 0.00804 | 74.138031 | 4.318 | 4.333 | yes |
| 1 | 24 | 1 | HiGHS | OPTIMAL | yes | 0.00000 | 0.00501 | 74.135583 | 0.025 | 0.027 | yes |
| 1 | 24 | 2 | CP-SAT | OPTIMAL | yes | 0.00808 | 0.02862 | 77.893131 | 0.153 | 0.170 | yes |
| 1 | 24 | 2 | HiGHS | OPTIMAL | yes | 0.00000 | 0.02153 | 77.887608 | 0.027 | 0.029 | yes |
| 4 | 24 | 0 | CP-SAT | FEASIBLE | no | 0.16212 | 0.17440 | 161.596674 | 60.005 | 60.090 | no |
| 4 | 24 | 0 | HiGHS | OPTIMAL | yes | 0.00000 | 0.01295 | 161.565086 | 4.706 | 4.714 | yes |
| 4 | 24 | 1 | CP-SAT | FEASIBLE | no | 0.01949 | 0.05834 | 42.846156 | 60.009 | 60.098 | no |
| 4 | 24 | 1 | HiGHS | OPTIMAL | yes | 0.00000 | 0.04017 | 42.833605 | 0.589 | 0.599 | yes |
| 4 | 24 | 2 | CP-SAT | OPTIMAL | yes | 0.00362 | 0.01266 | 143.390485 | 7.420 | 7.516 | yes |
| 4 | 24 | 2 | HiGHS | OPTIMAL | yes | 0.00000 | 0.00976 | 143.385325 | 0.274 | 0.286 | yes |
| 8 | 24 | 0 | CP-SAT | FEASIBLE | no | 0.19295 | 0.20501 | 153.628939 | 60.013 | 60.200 | no |
| 8 | 24 | 0 | HiGHS | OPTIMAL | yes | 0.00000 | 0.01073 | 153.555048 | 5.679 | 5.697 | yes |
| 8 | 24 | 1 | CP-SAT | UNKNOWN | no | n/a | n/a | n/a | 60.015 | 60.296 | no |
| 8 | 24 | 1 | HiGHS | OPTIMAL | yes | 0.00342 | 0.01860 | 255.198772 | 1.220 | 1.249 | yes |
| 8 | 24 | 2 | CP-SAT | FEASIBLE | no | 0.12965 | 0.14292 | 308.193485 | 60.020 | 60.529 | no |
| 8 | 24 | 2 | HiGHS | OPTIMAL | yes | 0.00891 | 0.02277 | 308.158676 | 14.534 | 14.608 | yes |
| 8 | 72 | 0 | HiGHS | TIME_LIMIT | no | 0.39326 | 0.40063 | 869.992304 | 60.042 | 60.100 | no |
| 8 | 72 | 1 | HiGHS | TIME_LIMIT | no | 0.46040 | 0.46663 | 966.771115 | 60.056 | 60.131 | no |
| 8 | 72 | 2 | HiGHS | TIME_LIMIT | no | 0.46359 | 0.47154 | 671.680823 | 60.055 | 60.122 | no |
| 16 | 24 | 0 | HiGHS | OPTIMAL | yes | 0.00982 | 0.02293 | 535.351076 | 41.598 | 41.671 | yes |
| 16 | 24 | 1 | HiGHS | OPTIMAL | yes | 0.00150 | 0.01403 | 582.465081 | 25.007 | 25.065 | yes |
| 16 | 24 | 2 | HiGHS | OPTIMAL | yes | 0.00794 | 0.01826 | 407.383418 | 5.154 | 5.221 | yes |
| 16 | 168 | 0 | HiGHS | TIME_LIMIT | no | 0.62207 | 0.62760 | 2970.205986 | 60.167 | 60.555 | no |
| 16 | 168 | 1 | HiGHS | TIME_LIMIT | no | 3.91092 | 3.92398 | 3568.045924 | 60.745 | 61.006 | no |
| 32 | 168 | 0 | HiGHS | TIME_LIMIT | no | 0.32284 | 0.32951 | 8734.912973 | 125.241 | 126.145 | no |
| 32 | 168 | 1 | HiGHS | TIME_LIMIT | no | n/a | n/a | n/a | 61.931 | 62.783 | no |

### Escalated instances (every scheduled solver missed)

| M | T | Seed | Solver | Status | Certified gap % | Solve s | Wall s | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 72 | 0 | HiGHS | TIME_LIMIT | 0.40063 | 60.042 | 60.100 | solve time 60.042s > target |
| 8 | 72 | 1 | HiGHS | TIME_LIMIT | 0.46663 | 60.056 | 60.131 | solve time 60.056s > target |
| 8 | 72 | 2 | HiGHS | TIME_LIMIT | 0.47154 | 60.055 | 60.122 | solve time 60.055s > target |
| 16 | 168 | 0 | HiGHS | TIME_LIMIT | 0.62760 | 60.167 | 60.555 | certified gap 0.62760% > target |
| 16 | 168 | 1 | HiGHS | TIME_LIMIT | 3.92398 | 60.745 | 61.006 | certified gap 3.92398% > target |
| 32 | 168 | 0 | HiGHS | TIME_LIMIT | 0.32951 | 125.241 | 126.145 | solve time 125.241s > target |
| 32 | 168 | 1 | HiGHS | TIME_LIMIT | n/a | 61.931 | 62.783 | no certified incumbent (1) |

### Failing runs covered by another solver on the same instance

| M | T | Seed | Solver | Status | Certified gap % | Solve s | Wall s | Covered by | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 24 | 0 | CP-SAT | FEASIBLE | 0.17440 | 60.005 | 60.090 | HiGHS | solve time 60.005s > target |
| 4 | 24 | 1 | CP-SAT | FEASIBLE | 0.05834 | 60.009 | 60.098 | HiGHS | solve time 60.009s > target |
| 8 | 24 | 0 | CP-SAT | FEASIBLE | 0.20501 | 60.013 | 60.200 | HiGHS | solve time 60.013s > target |
| 8 | 24 | 1 | CP-SAT | UNKNOWN | n/a | 60.015 | 60.296 | HiGHS | no certified incumbent (UNKNOWN) |
| 8 | 24 | 2 | CP-SAT | FEASIBLE | 0.14292 | 60.020 | 60.529 | HiGHS | solve time 60.020s > target |

### Gate summary

| Gate item | Value |
| --- | --- |
| Strict criterion | certified nonlinear gap <= 0.50% AND measured solve time <= 60.0 s, no grace |
| Single-microgrid scenarios meeting | 6/6 |
| MMG-UC instances meeting under at least one scheduled solver | 12/19 |
| MMG-UC solver runs | 28 (19 HiGHS + 9 CP-SAT) |
| Escalated instances (every scheduled solver missed) | 7 |
| Failing solver runs (including covered) | 12 |
| Worst-case solve time | 125.241 s |
| Worst-case wall time | 126.145 s |
| Worst-case certified gap | 3.92398% |
| Escalation triggered | yes |
| Gate outcome | bottleneck_requires_exp005_preregistration |

### Measured PWL gap versus the analytic bound

| Case | Max measured gap USD | Analytic bound USD | Max gap / bound |
| --- | --- | --- | --- |
| Single microgrid (12 MILP runs) | 0.015820 | 0.075937 | 29.167% |
| MMG-UC (26 certified runs) | 0.584373 | 10.708270 | 27.885% |

## Gate definition and outcome

The pre-committed criterion is strict and uniform: a solver run meets the target only when its **certified nonlinear gap is `<= 0.50%`** *and* its **measured solver-call time is `<= 60.0 s`**, with `timer_allowance_s = 0.0` (no grace; a full-limit run measured just above 60 s fails). It applies to every scheduled solver run, and a single-microgrid scenario counts only when both MILP modes meet it. Escalation is per instance, not per grid point and not seed-aggregated: a `(M, T, seed)` MMG-UC instance escalates when every solver scheduled on it misses the criterion (on HiGHS-only rows, a single HiGHS miss fails that instance). Failing runs are listed explicitly — every failing run, including those covered by another solver on the same instance — and incomplete coverage is rejected rather than passing.

Frozen receipt gate: `escalation_triggered: true`, `outcome: "bottleneck_requires_exp005_preregistration"`, `single_all_meet_target: true`, `single_scenarios_meeting: 6/6`, `mmg_instances_meeting: 12/19`, `mmg_instance_escalations` = 7 instances, `failing_solver_runs` = 12 runs, `strict_unsolved_runs` = 7 runs, `worst_case_solve_time_s: 125.241`, `worst_case_wall_time_s: 126.145`, `worst_case_certified_gap_pct: 3.92398`. The gate reason reads: `6/6 single-microgrid scenarios meet the <= 0.50% certified gap target within 60.0 s in both MILP modes; 12/19 MMG-UC instances meet the target under at least one scheduled solver; 7 MMG-UC instance(s) miss it under every scheduled solver (7 strict-unsolved run(s) recorded); 12 failing solver run(s) recorded.`

How the 12 failing runs break down:

- **Eight are latency misses.** Seven finish just over the strict 60 s budget while certifying a gap inside `0.50%`: CP-SAT at `M=4/T=24` seeds `0,1` (`60.005 s`, `60.009 s`) and `M=8/T=24` seeds `0,2` (`60.013 s`, `60.020 s`), all covered by HiGHS on the same instance; and HiGHS at `M=8/T=72` seeds `0,1,2` (`60.042 s`, `60.056 s`, `60.055 s`). The eighth, `M=32/T=168` seed `0`, overran its `60 s` `time_limit` to `125.241 s` solve / `126.145 s` wall with a certified gap of `0.32951%`; the measured-solve-time rule correctly marks it failed. That overrun is HiGHS presolve, which is not interruptible by `time_limit`, not a timer artifact.
- **Two are no-incumbent misses**: CP-SAT at `M=8/T=24` seed `1` returns `UNKNOWN` with no certified incumbent at `60.015 s` (covered by HiGHS at `0.01860%` in `1.220 s`), and HiGHS at `M=32/T=168` seed `1` hits its time limit at `61.931 s` with the primal still at the lower/fixed bound and no incumbent at all.
- **Two are genuine certified-gap misses**: `M=16/T=168` seed `0` at `0.62760%` (`60.167 s`) and `M=16/T=168` seed `1` at `3.92398%` (`60.745 s`), the worst gap recorded. The `3.92398%` figure is the strict failure that a `3.9%`-class summary must not round away; it is not a rounding artifact of the raw solver gap (`3.91092%`).

The bottleneck is therefore size-dependent and honest: all six single-microgrid scenarios and all twelve `T=24` MMG-UC instances are solved under the strict criterion by at least one scheduled solver, while every escalated instance is a multi-day horizon (`T=72` at `M=8`, `T=168` at `M=16` and `M=32`) that no scheduled solver can certify within 60 s. The gate outcome is **not** `classically_solved`: Tier-0 cannot claim a classical solution under the precommitted strict criterion. An `EXP-005` preregistration (a QUBO/QAOA or other quantum encoding of the escalated multi-day unit-commitment instances, with its own classical baseline and thresholds committed before execution) is required before any quantum execution. No quantum code was executed here.

Reopen condition and next step: `EXP-005` must be preregistered as a `planned` experiment with the escalated instances, metrics, thresholds, and cost caps fixed in advance; it is not authorized by this review and must not be run until that preregistration is merged. Any relaxation of the `60 s / 0.50%` criterion (for example the unadopted `10 s / 0.10%` tier) would require a new precommitted protocol, not a retroactive reinterpretation of this receipt.

## Limitations

- The strict criterion is a hard `60.0 s` bound on the solver call with no grace. Seven failing runs miss only by `0.005-0.056 s` (`60.005-60.056 s`), so the latency verdict near the boundary is host-load sensitive even though the rule itself is fixed before the run.
- HiGHS presolve can overrun the `60 s` `time_limit`: `M=32/T=168` seed `0` measured `125.241 s` solve (`126.145 s` wall) although its certified gap (`0.32951%`) was inside the target. The measured-solve-time gate correctly records that run as failed; the receipt does not silently clamp the time to the requested limit. Anyone re-running the sweep should expect occasional presolve overruns on the largest instances.
- Timing and incumbents vary between repeated clean runs even though the gate verdict does not. Two clean-tree receipts (`0490d16`, `265b2b7`) produced the same outcome — `6/6` single scenarios, `12/19` instances meeting, `7` escalated instances, `12` failing runs, `7` strict-unsolved runs — while individual values moved materially: `M=32/T=168` seed `1` held an incumbent at `1.32533%` in the earlier run and returned no incumbent here; `M=32/T=168` seed `0` took `60.089 s` earlier and `125.241 s` here; `M=16/T=168` seed `1` moved from `0.17183%` to `3.92398%`. The stable part is the 7-instance escalation set and the gate outcome; the exact per-run times and gaps are not portable performance guarantees.
- CP-SAT returns `UNKNOWN` without an incumbent at `M=8/T=24` seed `1` (`60.015 s`) and `FEASIBLE` (not proven optimal) at four other runs; it is a weaker solver than HiGHS on this formulation at `M >= 4`, and its `T=24` time-limit misses are all just over 60 s.
- CP-SAT uses `1e-9 USD` objective units instead of the approved `1e-3` millidollar unit (documented above); that deviation makes the comparison fair in cost accuracy but is not the approved setting.
- HiGHS options beyond SciPy's documented set (notably `threads`) are forwarded with a `RuntimeWarning`; single-threaded behaviour is enforced for BLAS/OpenMP, not proven for HiGHS internals by SciPy.
- The 24-segment PWL envelope's analytic worst case is `0.0019140625 USD/h` (single engineering), `0.0031640625 USD/h` (single upstream parity), and instance-dependent for MMG-UC; measured gaps stay below `30%` of the bound (max `29.167%` single, `27.885%` MMG-UC over the 26 certified runs). The retracted `< 5e-5 USD/hr` plan-sketch target is not met and is not claimed.
- Additions kept for plan compatibility (tie limit `150 kW`, feed-in tariff `0.90`, curtailment, per-day/hour factors, SOC/terminal rules, islanding windows) are part of the frozen formulation, not tunable post-hoc knobs.
- All timings and gaps come from one host, one thread per BLAS/OpenMP pool, and the frozen seed set, so they are not portable performance guarantees.
- The benchmark is a classical Tier-0 grounding only. It contains no quantum encoding, resource estimate, or advantage claim.
- `Human review: not reviewed`.

## Attribution and review

Prepared with AI assistance from the frozen receipt `benchmarks/microgrid_tier0/results.json` and the frozen benchmark sources on `2027-01-01`. The classical benchmark was executed locally on CPU with `0.00 USD` marginal cloud cost. No quantum program was executed. `Human review: not reviewed`.
