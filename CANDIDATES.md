# Candidate questions and experiment status

The table separates untested ideas from questions with [recorded experiments](EXPERIMENTS.md). A completed experiment is not evidence of a practical advantage on its own. Promote an item to an experiment only after defining a classical baseline, evaluation data, and a useful success threshold. Close or defer candidates that cannot be tied to a real project bottleneck.

| Candidate | Project | Possible quantum approach | Classical comparison | Current state |
| --- | --- | --- | --- | --- |
| Molecular electronic-structure subproblem | `regen-workbench` | Test a small, justified active-space problem with a quantum chemistry algorithm on a simulator, then physical QPU only if the simulation supports it | Best suitable classical quantum-chemistry method on the same Hamiltonian and accuracy target | Not designed or run; speculative research candidate |
| Discrete assignment or scheduling subproblem | Robotics project(s) | Encode a bounded problem as QUBO/BQM for an annealing or gate-based approach | A tuned classical solver such as OR-Tools, with identical constraints and objective | Tested on CPU simulators only, both `worked-no-advantage`: `EXP-001` (16-qubit penalty QAOA vs. SciPy HiGHS MILP) and `EXP-002` (constraint-preserving mixers up to 8x8 vs. tuned OR-Tools CP-SAT, HiGHS, and local search). `EXP-002` needed fewer samples than local search under its preregistered count, but not at every size under stricter counting. Sizes above 8x8, gate noise, and real scheduling data remain untested |

A proposed use should be omitted if a simpler feature, classical algorithm, or better data would solve the underlying project problem more directly.
