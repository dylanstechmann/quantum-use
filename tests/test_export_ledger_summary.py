"""Unit tests for tools/export_ledger_summary.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.export_ledger_summary as els  # noqa: E402


EXECUTED_REPORT = """# EXP-001: Fixture benchmark

## Record

- **ID:** EXP-001
- **Date (UTC):** 2026-12-27
- **Project:** demo-project
- **Project revision / commit:** `0000000`
- **Owner or agent contributors:** Personal hobby test; AI-assisted
- **Human review:** not reviewed
- **Verdict:** worked-no-advantage

## Project question and hypothesis

- **Project task:** Assign 4 items cleanly.
- **Current classical method:** HiGHS MILP.
- **Hypothesis:** Simulated QAOA might match HiGHS on small assignments.
- **Success threshold:** Mean gap <= 1.0% and runtime <= 1.0x HiGHS.
- **Why quantum is a candidate:** Quadratic assignment maps directly to QUBO.

## Method and execution

- **Algorithm / model:** QAOA p=1..2
- **Execution type:** ideal simulator
- **Framework and version:** Python 3.12; NumPy 1.26.4
- **Provider, device, and device/calibration date:** N/A
- **Problem size:** 16 qubits, 20 instances
- **Circuit details:** Depth 1..2, 4,096 shots
- **Input and evaluation data:** Synthetic seed 1
- **Reproduction command / notebook:** `python run.py`

## Baseline and measurements

| Metric | Quantum result | Classical baseline | Useful threshold | Notes / uncertainty |
| --- | --- | --- | --- | --- |
| Task quality / validity | 0.00% gap | 0.00% gap | Mean gap <= 1.0% | 20/20 valid |
| Wall-clock time (include queue time) | 2.0 s; 0 s queue | 0.01 s; 0 s queue | <= 1.0x baseline | Local CPU |
| Compute or provider cost | 0.00 USD | 0.00 USD | <= 0.00 USD | Local CPU |
| Reliability / run-to-run variation | 0.2 pp | 0.0 pp | <= 0.5 pp | 5 seeds |

## Results

- **Execution outcome:** Completed all 20 instances.
- **Task-validity outcome:** All runs valid.
- **Comparison outcome:** Slower than baseline.
- **Artifacts:** `experiments/EXP-001/results.json`
- **Limitations:** Synthetic noiseless simulation only.

## Decision

- **Project decision:** defer
- **Reason:** Classical baseline is much faster.
- **What would change the decision:** Better scaling on larger real instances.
- **Next step and owner:** Owner review.
"""

PLANNED_REPORT = """# EXP-002: Planned noisy follow-up

## Record

- **ID:** EXP-002
- **Date (UTC):** 2026-12-28
- **Project:** demo-project
- **Project revision / commit:** `0000000`
- **Owner or agent contributors:** Personal hobby test; AI-assisted preregistration
- **Human review:** not reviewed
- **Verdict:** planned

## Project question and hypothesis

- **Project task:** Evaluate noisy feasibility on 4-item assignment.
- **Current classical method:** HiGHS MILP and tabu search.
- **Hypothesis:** Swap mixer preserves >= 50% feasibility at p_2q = 1e-4.
- **Success threshold:** Raw feasibility >= 50% and stricter ratio <= 0.50.
- **Why quantum is a candidate:** Constraint-preserving mixer removes penalty terms.

## Method and execution

- **Algorithm / model:** Swap-mixer QAOA p=2
- **Execution type:** noisy simulator
- **Framework and version:** Python 3.12; NumPy
- **Provider, device, and device/calibration date:** unknown
- **Problem size:** 17 qubits, 20 instances
- **Circuit details:** Depth 2, 2,048 trajectories
- **Input and evaluation data:** Synthetic seed 2
- **Reproduction command / notebook:** unknown

## Baseline and measurements

| Metric | Quantum result | Classical baseline | Useful threshold | Notes / uncertainty |
| --- | --- | --- | --- | --- |
| Task quality / validity | unknown | unknown | Mean gap <= 1.0% | Preregistered |
| Wall-clock time (include queue time) | unknown | unknown | <= 0.10 s | Preregistered |
| Compute or provider cost | unknown | unknown | <= 0.00 USD | Local CPU |
| Reliability / run-to-run variation | unknown | unknown | <= 0.5 pp | 5 seeds |

## Results

- **Execution outcome:** unknown
- **Task-validity outcome:** unknown
- **Comparison outcome:** unknown
- **Artifacts:** unknown
- **Limitations:** Synthetic noise model only; unreviewed.

## Decision

- **Project decision:** unknown
- **Reason:** unknown
- **What would change the decision:** unknown
- **Next step and owner:** Owner reviews preregistration before execution.
"""

INDEX_TEXT = """# Experiment index

| ID | Project | Question | Execution | Verdict | Report |
| --- | --- | --- | --- | --- | --- |
| EXP-001 | demo-project | Does ideal QAOA beat HiGHS? | ideal simulator | worked-no-advantage | [EXP-001](experiments/EXP-001.md) |
| EXP-002 | demo-project | Does noisy swap QAOA keep >= 50% feasibility? | noisy simulator | planned | [EXP-002](experiments/EXP-002.md) |
"""

CANDIDATES_TEXT = """# Candidate questions

| Candidate | Project | Possible quantum approach | Classical comparison | Current state |
| --- | --- | --- | --- | --- |
| Molecular electronic-structure subproblem | `regen-workbench` | Active-space VQE | PySCF FCI | Untested |
| Interrupted microgrid energy dispatch | `microgrid-mail` | QUBO dispatch | HiGHS MILP | Untested |
"""


def _write(root: Path, relative: str, text: str) -> Path:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    return target


class ExportLedgerSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        _write(self.root, "EXPERIMENTS.md", INDEX_TEXT)
        _write(self.root, "CANDIDATES.md", CANDIDATES_TEXT)
        _write(self.root, "experiments/EXP-001.md", EXECUTED_REPORT)
        _write(self.root, "experiments/EXP-002.md", PLANNED_REPORT)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def run_cli(self, *extra: str) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = els.main(["--root", str(self.root), *extra])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_valid_ledger_exports_deterministic_summary(self) -> None:
        code, stdout, stderr = self.run_cli()
        self.assertEqual(code, 0, msg=stderr)
        self.assertEqual(stderr, "")
        data = json.loads(stdout)
        self.assertEqual(data["schema_id"], els.SCHEMA_ID)
        self.assertEqual(data["schema_version"], els.SCHEMA_VERSION)
        self.assertTrue(data["ledger_valid"])
        self.assertEqual(
            data["epistemic_boundaries"],
            {
                "scientific_validity_established": False,
                "quantum_advantage_claimed": False,
                "human_review_verified_by_tool": False,
                "offline_structural_summary_only": True,
            },
        )
        counts = data["counts"]
        self.assertEqual(counts["total_experiments"], 2)
        self.assertEqual(counts["executed_experiments"], 1)
        self.assertEqual(counts["planned_experiments"], 1)
        self.assertEqual(counts["human_reviewed_experiments"], 0)
        self.assertEqual(counts["unreviewed_experiments"], 2)
        self.assertEqual(counts["candidates"], 2)
        self.assertEqual(counts["by_verdict"]["worked-no-advantage"], 1)
        self.assertEqual(counts["by_verdict"]["planned"], 1)
        self.assertEqual(counts["by_execution_type"]["ideal simulator"], 1)
        self.assertEqual(counts["by_execution_type"]["noisy simulator"], 1)
        self.assertEqual(counts["by_decision"]["defer"], 1)
        self.assertEqual(counts["by_decision"]["unknown"], 1)
        self.assertEqual([row["id"] for row in data["experiments"]], ["EXP-001", "EXP-002"])
        self.assertEqual(len(data["experiments"][0]["report_sha256"]), 64)
        self.assertEqual(
            [row["candidate"] for row in data["candidates"]],
            ["Molecular electronic-structure subproblem", "Interrupted microgrid energy dispatch"],
        )
        self.assertEqual(data["scope_baseline"], {"present": False})

    def test_invalid_ledger_fails_closed_and_writes_no_output(self) -> None:
        _write(
            self.root,
            "experiments/EXP-001.md",
            EXECUTED_REPORT.replace("- **Verdict:** worked-no-advantage", "- **Verdict:** invalid-token"),
        )
        out_path = self.root / "summary.json"
        code, stdout, stderr = self.run_cli("--out", str(out_path))
        self.assertEqual(code, 1)
        self.assertEqual(stdout, "")
        self.assertIn("INVALID_VERDICT", stderr)
        self.assertFalse(out_path.exists())

    def test_out_no_overwrite_force_and_check_round_trip(self) -> None:
        out_path = self.root / "summary.json"
        code, stdout, stderr = self.run_cli("--out", str(out_path))
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("Wrote", stdout)
        original = out_path.read_text(encoding="utf-8")

        # Refuses overwrite without --force.
        code, _, stderr = self.run_cli("--out", str(out_path))
        self.assertEqual(code, 2)
        self.assertIn("refusing to overwrite", stderr)

        # --check passes on exact match.
        code, stdout, stderr = self.run_cli("--check", str(out_path))
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("matches", stdout)

        # --check fails on mismatch.
        out_path.write_text(original + "\n", encoding="utf-8", newline="\n")
        code, _, stderr = self.run_cli("--check", str(out_path))
        self.assertEqual(code, 1)
        self.assertIn("mismatch", stderr)

        # --force overwrites an existing regular file cleanly.
        code, _, stderr = self.run_cli("--out", str(out_path), "--force")
        self.assertEqual(code, 0, msg=stderr)
        self.assertEqual(out_path.read_text(encoding="utf-8"), original)

    def test_symlink_output_is_rejected_even_with_force(self) -> None:
        out_path = self.root / "summary.json"
        with mock.patch.object(Path, "is_symlink", return_value=True):
            code, _, stderr = self.run_cli("--out", str(out_path), "--force")
        self.assertEqual(code, 2)
        self.assertIn("symbolic link", stderr)
        self.assertFalse(out_path.exists())

    def test_malformed_scope_baseline_fails_closed(self) -> None:
        _write(self.root, "scope-baseline.json", '{"schema_version": 1, "schema_version": 1}')
        code, stdout, stderr = self.run_cli()
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("duplicate JSON key", stderr)

        _write(self.root, "scope-baseline.json", '{"schema_version": NaN}')
        code, stdout, stderr = self.run_cli()
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("non-standard JSON constant", stderr)

    def test_valid_scope_baseline_metadata_is_summarized(self) -> None:
        digest = "a" * 64
        head = "b" * 40
        _write(
            self.root,
            "scope-baseline.json",
            json.dumps(
                {
                    "schema_version": 1,
                    "generated_at_utc": "2026-12-28",
                    "head_commit_at_generation": head,
                    "protected_files": {"README.md": digest, "EXPERIMENTS.md": digest},
                    "frozen_evidence": {"experiments/EXP-001/results.json": digest},
                }
            ),
        )
        code, stdout, stderr = self.run_cli()
        self.assertEqual(code, 0, msg=stderr)
        data = json.loads(stdout)
        self.assertTrue(data["scope_baseline"]["present"])
        self.assertEqual(data["scope_baseline"]["protected_file_count"], 2)
        self.assertEqual(data["scope_baseline"]["frozen_evidence_count"], 1)
        self.assertEqual(data["scope_baseline"]["head_commit_at_generation"], head)
        self.assertEqual(len(data["scope_baseline"]["sha256"]), 64)

    def test_symlink_candidates_file_fails_closed(self) -> None:
        original_is_symlink = Path.is_symlink

        def fake_is_symlink(path_self: Path) -> bool:
            if path_self.name == "CANDIDATES.md":
                return True
            return original_is_symlink(path_self)

        with mock.patch.object(Path, "is_symlink", fake_is_symlink):
            code, stdout, stderr = self.run_cli()
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("symbolic link", stderr)

    def test_invalid_cli_flag_combinations_exit_two(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            self.run_cli("--force")
        self.assertEqual(raised.exception.code, 2)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            self.run_cli("--out", str(self.root / "a.json"), "--check", str(self.root / "b.json"))
        self.assertEqual(raised.exception.code, 2)

    def test_live_repository_exports_consistent_summary(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = els.main(["--root", str(REPO_ROOT)])
        self.assertEqual(code, 0, msg=stderr.getvalue())
        data = json.loads(stdout.getvalue())
        self.assertTrue(data["ledger_valid"])
        self.assertFalse(data["epistemic_boundaries"]["quantum_advantage_claimed"])
        self.assertTrue(data["scope_baseline"]["present"])
        ids = [row["id"] for row in data["experiments"]]
        self.assertIn("EXP-001", ids)
        self.assertIn("EXP-002", ids)
        self.assertEqual(data["counts"]["total_experiments"], len(ids))
        self.assertEqual(
            data["counts"]["executed_experiments"] + data["counts"]["planned_experiments"],
            data["counts"]["total_experiments"],
        )


if __name__ == "__main__":
    unittest.main()
