import errno
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.validate_experiments as ve
from tools.validate_experiments import (
    ExperimentReport,
    FieldValue,
    IndexEntry,
    MetricRow,
    ValidationIssue,
    main,
    parse_index,
    parse_report,
    validate_index,
    validate_report,
    validate_repository,
)


SCRIPT = REPO_ROOT / "tools" / "validate_experiments.py"
TEMPLATE_PATH = REPO_ROOT / "EXPERIMENT_TEMPLATE.md"
PLACEHOLDER = "| — | — | No experiment runs recorded | — | — | — |"


def index_text(*rows):
    body = "\n".join(rows) if rows else PLACEHOLDER
    return (
        "# Experiment index\n\n"
        "| ID | Project | Question | Execution | Verdict | Report |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        f"{body}\n"
    )


def index_row(
    report_id,
    project="Project",
    execution="ideal simulator",
    verdict="planned",
    target=None,
    question="A concise question",
    report_cell=None,
):
    target = target or f"experiments/{report_id}.md"
    cell = report_cell if report_cell is not None else f"[{report_id}]({target})"
    return f"| {report_id} | {project} | {question} | {execution} | {verdict} | {cell} |"


def report_text(report_id="case-1", verdict="planned", execution="ideal simulator"):
    executed = verdict in {"worked-no-advantage", "helpful-in-project"}
    quantum = "measured" if executed else "unknown"
    outcome = "Completed; local log recorded." if executed else "unknown"
    validity = "Valid for the task." if executed else "unknown"
    comparison = "Threshold comparison recorded." if executed else "unknown"
    artifacts = "Synthetic local artifacts recorded." if executed else "unknown"
    limitations = "Synthetic test limitations." if executed else "unknown"
    provider = "N/A"
    circuit = "Depth 4; two-qubit gates; shots: 1024"
    wall = "1.0 s" if executed else "unknown"
    cost = "0 USD" if executed else "unknown"
    if execution == "classical GPU simulation":
        provider = "Local workstation; NVIDIA RTX 4090 (24 GB); N/A"
    elif execution == "physical QPU":
        provider = "Provider: Example; device: Device 1; calibration date: 2026-11-14"
        if verdict in {"worked-no-advantage", "helpful-in-project", "inconclusive"}:
            wall = "1.0 s; queue: 2.0 s"
            cost = "1 USD"
    return f"""# Synthetic test report

## Record

- **ID:** {report_id}
- **Date (UTC):** 2026-11-15
- **Project:** Project
- **Project revision / commit:** test-revision
- **Owner or agent contributors:** Agent-assisted synthetic test
- **Human review:** not reviewed
- **Verdict:** {verdict}

## Project question and hypothesis

- **Project task:** Validate a synthetic parser fixture.
- **Current classical method:** Existing classical implementation version 1.
- **Hypothesis:** The proposed method may change the measured outcome.
- **Success threshold:** Meet the preregistered useful threshold.
- **Why quantum is a candidate:** Synthetic rationale for the candidate approach.

## Method and execution

- **Algorithm / model:** Synthetic algorithm
- **Execution type:** {execution}
- **Framework and version:** Local framework 1.0
- **Provider, device, and device/calibration date:** {provider}
- **Problem size:** Four synthetic variables
- **Circuit details:** {circuit}
- **Input and evaluation data:** Synthetic fixture version 1
- **Reproduction command / notebook:** python synthetic_example.py

## Baseline and measurements

| Metric | Quantum result | Classical baseline | Useful threshold | Notes / uncertainty |
| --- | --- | --- | --- | --- |
| Task quality / validity | {quantum} | valid | >= valid | Synthetic evidence |
| Wall-clock time (include queue time) | {wall} | 1.0 s | <= 1.0 s | Synthetic timing |
| Compute or provider cost | {cost} | 0 USD | <= 1 USD | Synthetic cost |
| Reliability / run-to-run variation | {quantum} | stable | stable | Synthetic reliability |
| Other project-specific measure | {quantum} | baseline | threshold | Synthetic note |

## Results

- **Execution outcome:** {outcome}
- **Task-validity outcome:** {validity}
- **Comparison outcome:** {comparison}
- **Artifacts:** {artifacts}
- **Limitations:** {limitations}

## Decision

- **Project decision:** continue research
- **Reason:** Synthetic decision rationale.
- **What would change the decision:** A different measured result.
- **Next step and owner:** Owner reviews the synthetic fixture.
"""


class RepositoryTestCase(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.base = Path(self.tempdir.name)
        self.root = self.base / "repo"
        self.experiments = self.root / "experiments"
        self.experiments.mkdir(parents=True)
        self.index = self.root / "EXPERIMENTS.md"
        self.index.write_text(index_text(), encoding="utf-8")

    def write_report(self, report_id="case-1", text=None):
        path = self.experiments / f"{report_id}.md"
        path.write_text(text if text is not None else report_text(report_id), encoding="utf-8")
        return path

    def validate(self):
        return validate_repository(self.root)

    def codes(self):
        return {issue.code for issue in self.validate()}

    def assertValid(self):
        self.assertEqual([], [str(issue) for issue in self.validate()])

    def use_report(self, report_id="case-1", verdict="planned", execution="ideal simulator", text=None):
        self.write_report(report_id, text if text is not None else report_text(report_id, verdict, execution))
        self.index.write_text(
            index_text(index_row(report_id, execution=execution, verdict=verdict)),
            encoding="utf-8",
        )


class ValidatorTests(RepositoryTestCase):
    def test_frozen_and_immutable_dataclasses_and_empty_placeholder(self):
        for cls in (FieldValue, MetricRow, ExperimentReport, IndexEntry, ValidationIssue):
            self.assertTrue(cls.__dataclass_params__.frozen)
        report = ExperimentReport(
            Path("case-1.md"),
            {"ID": FieldValue("case-1", 1)},
            {"Record": 1},
            [MetricRow("m", "q", "c", "t", "n", 10)],
        )
        self.assertIsInstance(report.metric_rows, tuple)
        with self.assertRaises(TypeError):
            report.fields["ID"] = FieldValue("mutated", 2)  # type: ignore[index]
        with self.assertRaises(TypeError):
            report.sections["Record"] = 2  # type: ignore[index]
        self.assertValid()

    def test_actual_repository_passes_with_gitkeep(self):
        self.assertTrue((REPO_ROOT / "experiments" / ".gitkeep").is_file())
        self.assertEqual([], [str(issue) for issue in validate_repository(REPO_ROOT)])
        (self.experiments / ".gitkeep").write_text("", encoding="utf-8")
        self.assertValid()

    def test_empty_ledger_requires_placeholder(self):
        self.index.write_text(index_text().replace(PLACEHOLDER + "\n", ""), encoding="utf-8")
        self.assertIn("MISSING_PLACEHOLDER", self.codes())

    def test_valid_planned_and_executed_simulator_reports(self):
        for verdict in ("planned", "worked-no-advantage", "helpful-in-project"):
            for execution in ("ideal simulator", "noisy simulator", "classical GPU simulation"):
                with self.subTest(verdict=verdict, execution=execution):
                    self.use_report(verdict=verdict, execution=execution)
                    self.assertValid()

    def test_planned_preregistration_allows_unknown_post_execution_fields(self):
        text = (
            report_text(verdict="planned")
            .replace("- **Reproduction command / notebook:** python synthetic_example.py", "- **Reproduction command / notebook:** unknown")
            .replace("| Task quality / validity | unknown | valid |", "| Task quality / validity | unknown | unknown |")
            .replace("| Wall-clock time (include queue time) | unknown | 1.0 s |", "| Wall-clock time (include queue time) | unknown | `unknown` |")
            .replace("| Compute or provider cost | unknown | 0 USD |", "| Compute or provider cost | `unknown` | unknown |")
            .replace("| Reliability / run-to-run variation | unknown | stable |", "| Reliability / run-to-run variation | unknown | unknown |")
            .replace("- **Project decision:** continue research", "- **Project decision:** unknown")
            .replace("- **Reason:** Synthetic decision rationale.", "- **Reason:** `unknown`")
            .replace("- **What would change the decision:** A different measured result.", "- **What would change the decision:** unknown")
            .replace("- **Next step and owner:** Owner reviews the synthetic fixture.", "- **Next step and owner:** unknown")
        )
        self.use_report(verdict="planned", text=text)
        self.assertValid()

        # Planned still requires preregistered question, hypothesis, threshold, algorithm, execution type,
        # and rejects N/A placeholders in post-execution fields/baselines (use 'unknown' instead).
        for old, new, expected in (
            ("Validate a synthetic parser fixture.", "unknown", "MISSING_FIELD"),
            ("The proposed method may change the measured outcome.", "unknown", "MISSING_FIELD"),
            ("Meet the preregistered useful threshold.", "unknown", "MISSING_FIELD"),
            ("Synthetic algorithm", "unknown", "MISSING_FIELD"),
            (">= valid", "unknown", "MISSING_THRESHOLD"),
            ("- **Project decision:** unknown", "- **Project decision:** N/A", "MISSING_FIELD"),
            ("- **Reproduction command / notebook:** unknown", "- **Reproduction command / notebook:** N/A", "MISSING_FIELD"),
            ("| Task quality / validity | unknown | unknown |", "| Task quality / validity | unknown | N/A |", "MISSING_BASELINE"),
        ):
            with self.subTest(old=old, expected=expected):
                self.use_report(verdict="planned", text=text.replace(old, new))
                self.assertIn(expected, self.codes())

    def test_executed_verdicts_reject_unknown_decision_repro_and_baseline(self):
        for verdict in ("worked-no-advantage", "helpful-in-project", "failed", "inconclusive"):
            base = report_text(verdict=verdict)
            if verdict in {"failed", "inconclusive"}:
                base = base.replace(
                    "- **Execution outcome:** unknown",
                    "- **Execution outcome:** Job ended with log.",
                ).replace(
                    "- **Limitations:** unknown",
                    "- **Limitations:** Synthetic run only.",
                )
            for old, new, expected in (
                ("- **Reproduction command / notebook:** python synthetic_example.py", "- **Reproduction command / notebook:** unknown", "MISSING_FIELD"),
                ("- **Project decision:** continue research", "- **Project decision:** unknown", "MISSING_FIELD"),
                ("- **Reason:** Synthetic decision rationale.", "- **Reason:** unknown", "MISSING_FIELD"),
                ("| Task quality / validity | measured | valid |" if verdict in {"worked-no-advantage", "helpful-in-project"} else "| Task quality / validity | unknown | valid |",
                 "| Task quality / validity | measured | unknown |" if verdict in {"worked-no-advantage", "helpful-in-project"} else "| Task quality / validity | unknown | unknown |",
                 "MISSING_BASELINE"),
            ):
                with self.subTest(verdict=verdict, expected=expected):
                    self.use_report(verdict=verdict, text=base.replace(old, new))
                    self.assertIn(expected, self.codes())

    def test_backtick_placeholders_do_not_bypass_missing_checks_and_backtick_vocab_works(self):
        # Backtick-wrapped vocabulary values should align with template formatting and pass.
        valid_backticked = (
            report_text(verdict="planned", execution="ideal simulator")
            .replace("- **ID:** case-1", "- **ID:** `case-1`")
            .replace("- **Date (UTC):** 2026-11-15", "- **Date (UTC):** `2026-11-15`")
            .replace("- **Project:** Project", "- **Project:** `Project`")
            .replace("- **Human review:** not reviewed", "- **Human review:** `not reviewed`")
            .replace("- **Verdict:** planned", "- **Verdict:** `planned`")
            .replace("- **Execution type:** ideal simulator", "- **Execution type:** `ideal simulator`")
            .replace("- **Project decision:** continue research", "- **Project decision:** `continue research`")
        )
        self.write_report("case-1", valid_backticked)
        self.index.write_text(
            index_text(
                "| `case-1` | `Project` | Concise question | `ideal simulator` | `planned` | [`case-1`](experiments/case-1.md) |"
            ),
            encoding="utf-8",
        )
        self.assertValid()

        # Backtick-wrapped, nested-backtick, bare-backtick, angle-bracket, and bare-marker placeholders
        # must NOT bypass substantive checks.
        for placeholder in ("`unknown`", "`N/A`", "`—`", "`-`", "``", "``unknown``", "`` `unknown` ``", "```", "<your task>", "*", "+", "1."):
            with self.subTest(placeholder=placeholder):
                text = report_text(verdict="helpful-in-project").replace(
                    "Validate a synthetic parser fixture.",
                    placeholder,
                )
                self.use_report(verdict="helpful-in-project", text=text)
                self.assertIn("MISSING_FIELD", self.codes())

                metric_text = report_text(verdict="helpful-in-project").replace(
                    "| Task quality / validity | measured | valid | >= valid |",
                    f"| Task quality / validity | {placeholder} | {placeholder} | {placeholder} |",
                )
                self.use_report(verdict="helpful-in-project", text=metric_text)
                codes = self.codes()
                self.assertIn("MISSING_MEASUREMENT", codes)
                self.assertIn("MISSING_BASELINE", codes)
                self.assertIn("MISSING_THRESHOLD", codes)

    def test_untouched_template_prompts_and_raw_template_are_rejected(self):
        # Copying the actual repository EXPERIMENT_TEMPLATE.md untouched must fail.
        raw_template = TEMPLATE_PATH.read_text(encoding="utf-8")
        self.use_report(text=raw_template)
        codes = self.codes()
        self.assertIn("TEMPLATE_PLACEHOLDER", codes)
        self.assertIn("MISSING_FIELD", codes)
        self.assertIn("INVALID_DATE", codes)
        self.assertIn("INVALID_VERDICT", codes)
        self.assertIn("INVALID_EXECUTION", codes)

        prompt_cases = (
            ("Human review", "not reviewed", "`not reviewed` or name, scope, and reviewed revision"),
            ("Hypothesis", "The proposed method may change the measured outcome.", "What specific capability might the quantum approach add?"),
            ("Success threshold", "Meet the preregistered useful threshold.", "What measurable change would be useful to the project?"),
            ("Problem size", "Four synthetic variables", "Include qubits, variables, constraints, active space, or other relevant dimensions."),
            ("Circuit details", "Depth 4; two-qubit gates; shots: 1024", "Depth, gates, shots, and compilation/transpilation details, as applicable."),
            ("Circuit details", "Depth 4; two-qubit gates; shots: 1024", "Depth, gates, shots (or annealing reads/num_reads), and compilation/transpilation details, as applicable."),
            ("Input and evaluation data", "Synthetic fixture version 1", "Identify public or synthetic sources and immutable versions/hashes. Do not include sensitive data."),
            ("Execution outcome", "Completed; local log recorded.", "Did the job complete? What evidence supports this?"),
            ("Task-validity outcome", "Valid for the task.", "Was the answer correct and useful for the intended task?"),
            ("Comparison outcome", "Threshold comparison recorded.", "Did the quantum approach meet the pre-stated threshold against the baseline?"),
            ("Artifacts", "Synthetic local artifacts recorded.", "Link code, raw results, plots, logs, and relevant project issue/PR/commit."),
            ("Limitations", "Synthetic test limitations.", "Include simulator assumptions, hardware noise, missing baselines, data limitations, and reproducibility gaps."),
            ("Project decision", "continue research", "Adopt / continue research / defer / stop."),
            ("Project decision", "continue research", "`adopt` / `continue research` / `defer` / `stop` (or `unknown` while `planned`)"),
            ("What would change the decision", "A different measured result.", "State a concrete technical or project trigger."),
        )
        for field_name, old_val, prompt_val in prompt_cases:
            with self.subTest(field=field_name, prompt=prompt_val):
                text = report_text(verdict="helpful-in-project").replace(
                    f"- **{field_name}:** {old_val}",
                    f"- **{field_name}:** {prompt_val}",
                )
                self.use_report(verdict="helpful-in-project", text=text)
                issues = self.validate()
                self.assertEqual(["TEMPLATE_PLACEHOLDER"], [issue.code for issue in issues])

    def test_project_decision_vocabulary(self):
        for valid_decision in ("adopt", "Adopt", "continue research", "`defer`", "STOP"):
            with self.subTest(decision=valid_decision):
                text = report_text(verdict="helpful-in-project").replace(
                    "- **Project decision:** continue research",
                    f"- **Project decision:** {valid_decision}",
                )
                self.use_report(verdict="helpful-in-project", text=text)
                self.assertValid()

        text = report_text(verdict="helpful-in-project").replace(
            "- **Project decision:** continue research",
            "- **Project decision:** maybe later",
        )
        self.use_report(verdict="helpful-in-project", text=text)
        self.assertEqual(["INVALID_DECISION"], [issue.code for issue in self.validate()])

    def test_failed_and_inconclusive_allow_unknown_measurements_with_evidence(self):
        for verdict in ("failed", "inconclusive"):
            with self.subTest(verdict=verdict):
                text = (
                    report_text(verdict=verdict)
                    .replace(
                        "- **Execution outcome:** unknown",
                        "- **Execution outcome:** Job ended without a usable measurement; log inspected.",
                    )
                    .replace(
                        "- **Limitations:** unknown",
                        "- **Limitations:** No reliable measurement; synthetic data only.",
                    )
                )
                self.use_report(verdict=verdict, text=text)
                self.assertValid()

    def test_failed_and_inconclusive_require_execution_evidence_and_limitations(self):
        for verdict in ("failed", "inconclusive"):
            with self.subTest(verdict=verdict):
                self.use_report(verdict=verdict)
                codes = self.codes()
                self.assertIn("MISSING_EXECUTION_EVIDENCE", codes)
                self.assertIn("MISSING_LIMITATIONS", codes)

    def test_invalid_vocabulary_and_dates(self):
        self.use_report(
            text=report_text()
            .replace("ideal simulator", "laptop")
            .replace("**Verdict:** planned", "**Verdict:** success")
        )
        codes = self.codes()
        self.assertIn("INVALID_EXECUTION", codes)
        self.assertIn("INVALID_VERDICT", codes)
        for date in ("2026-02-30", "15-11-2026", "2026-1-5", "2026-11-15T00:00:00Z", "unknown", "`unknown`", "YYYY-MM-DD"):
            with self.subTest(date=date):
                self.use_report(text=report_text().replace("2026-11-15", date))
                issues = self.validate()
                self.assertEqual(["INVALID_DATE"], [issue.code for issue in issues])

    def test_missing_and_duplicate_fields_and_sections(self):
        text = report_text().replace("- **Project task:** Validate a synthetic parser fixture.\n", "")
        text = text.replace("## Decision\n", "", 1)
        text += "\n- **ID:** case-1\n\n## Results\n"
        self.use_report(text=text)
        codes = self.codes()
        self.assertIn("MISSING_FIELD", codes)
        self.assertIn("MISSING_SECTION", codes)
        self.assertIn("DUPLICATE_FIELD", codes)
        self.assertIn("DUPLICATE_SECTION", codes)
        self.assertIn("WRONG_SECTION", codes)

    def test_blank_and_deleted_preregistration_and_decision_fields_are_rejected_without_duplicates(self):
        labels = (
            "Project task",
            "Current classical method",
            "Hypothesis",
            "Success threshold",
            "Why quantum is a candidate",
            "Input and evaluation data",
            "Reproduction command / notebook",
            "Project decision",
            "Reason",
            "What would change the decision",
            "Next step and owner",
        )
        for label in labels:
            with self.subTest(mode="blank", label=label):
                lines = [
                    f"- **{label}:**" if line.startswith(f"- **{label}:**") else line
                    for line in report_text().splitlines()
                ]
                self.use_report(text="\n".join(lines) + "\n")
                issues = self.validate()
                self.assertEqual(["MISSING_FIELD"], [issue.code for issue in issues])

            with self.subTest(mode="deleted", label=label):
                lines = [line for line in report_text().splitlines() if not line.startswith(f"- **{label}:**")]
                self.use_report(text="\n".join(lines) + "\n")
                issues = self.validate()
                self.assertEqual(["MISSING_FIELD"], [issue.code for issue in issues])

    def test_baseline_table_missing_row_duplicate_row_duplicate_table_and_thresholds(self):
        # Executed verdict rejects unknown baseline and threshold; planned allows unknown baseline.
        text = report_text(verdict="helpful-in-project").replace(
            "| Task quality / validity | measured | valid | >= valid | Synthetic evidence |",
            "| Task quality / validity | measured | unknown | unknown | Synthetic evidence |",
        )
        self.use_report(verdict="helpful-in-project", text=text)
        codes = self.codes()
        self.assertIn("MISSING_BASELINE", codes)
        self.assertIn("MISSING_THRESHOLD", codes)

        # Missing table header produces MISSING_BASELINE_TABLE.
        self.use_report(
            text="\n".join(line for line in report_text().splitlines() if not line.startswith("| Metric")) + "\n"
        )
        self.assertIn("MISSING_BASELINE_TABLE", self.codes())

        # Missing one required metric row produces MISSING_METRIC_ROW.
        missing_row = "\n".join(
            line for line in report_text().splitlines() if not line.startswith("| Reliability / run-to-run variation")
        )
        self.use_report(text=missing_row + "\n")
        self.assertEqual(["MISSING_METRIC_ROW"], [issue.code for issue in self.validate()])

        # Duplicate metric row produces DUPLICATE_METRIC_ROW.
        dup_row_line = "| Task quality / validity | unknown | valid | >= valid | Synthetic evidence |"
        dup_row = report_text().replace(dup_row_line, f"{dup_row_line}\n{dup_row_line}")
        self.use_report(text=dup_row)
        self.assertEqual(["DUPLICATE_METRIC_ROW"], [issue.code for issue in self.validate()])

        # Duplicate baseline table header produces DUPLICATE_METRIC_TABLE.
        dup_table = report_text().replace(
            "## Results",
            (
                "| Metric | Quantum result | Classical baseline | Useful threshold | Notes / uncertainty |\n"
                "| --- | --- | --- | --- | --- |\n"
                "| Extra metric | unknown | baseline | threshold | note |\n\n"
                "## Results"
            ),
        )
        self.use_report(text=dup_table)
        self.assertEqual(["DUPLICATE_METRIC_TABLE"], [issue.code for issue in self.validate()])

    def test_positive_verdicts_require_task_validity_comparison_artifacts_and_measurements(self):
        for verdict in ("worked-no-advantage", "helpful-in-project"):
            with self.subTest(verdict=verdict):
                text = (
                    report_text(verdict=verdict)
                    .replace("- **Task-validity outcome:** Valid for the task.", "- **Task-validity outcome:** unknown")
                    .replace("- **Comparison outcome:** Threshold comparison recorded.", "- **Comparison outcome:** unknown")
                    .replace("- **Artifacts:** Synthetic local artifacts recorded.", "- **Artifacts:** unknown")
                    .replace(
                        "| Task quality / validity | measured | valid | >= valid |",
                        "| Task quality / validity | unknown | valid | >= valid |",
                    )
                )
                self.use_report(verdict=verdict, text=text)
                codes = self.codes()
                self.assertIn("MISSING_TASK_VALIDITY", codes)
                self.assertIn("MISSING_COMPARISON", codes)
                self.assertIn("MISSING_ARTIFACTS", codes)
                self.assertIn("MISSING_MEASUREMENT", codes)

    def test_qpu_requires_provider_device_date_shots_queue_time_and_cost(self):
        replacements = (
            ("Provider: Example;", "Supplier: Example;", "QPU_PROVIDER_REQUIRED"),
            ("device: Device 1;", "hardware: Hardware 1;", "QPU_DEVICE_REQUIRED"),
            ("calibration date: 2026-11-14", "calibration date: unknown", "QPU_DATE_REQUIRED"),
            ("calibration date: 2026-11-14", "calibration date: 2026-02-30", "QPU_DATE_REQUIRED"),
            ("shots: 1024", "depth 4", "QPU_SHOTS_REQUIRED"),
            ("queue: 2.0 s", "waiting 2.0 s", "QPU_QUEUE_REQUIRED"),
            ("1.0 s; queue: 2.0 s", "unknown", "QPU_TIME_REQUIRED"),
            ("| Compute or provider cost | 1 USD |", "| Compute or provider cost | unknown |", "QPU_COST_REQUIRED"),
        )
        for old, new, expected in replacements:
            with self.subTest(expected=expected, new=new):
                text = report_text(verdict="helpful-in-project", execution="physical QPU").replace(old, new)
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=text)
                issues = self.validate()
                self.assertEqual([expected], [issue.code for issue in issues])

    def test_qpu_provider_device_date_parsing_avoids_silent_misattribution(self):
        labelled = "Provider: Example; device: Device 1; calibration date: 2026-11-14"
        for value, expected_codes in (
            ("Provider: unknown; device: Device 1; calibration date: 2026-11-14", {"QPU_PROVIDER_REQUIRED"}),
            ("Provider: `unknown`; device: Device 1; calibration date: 2026-11-14", {"QPU_PROVIDER_REQUIRED"}),
            ("Provider: N/A; device: Device 1; calibration date: 2026-11-14", {"QPU_PROVIDER_REQUIRED"}),
            ("Provider: Example; device: `N/A`; calibration date: 2026-11-14", {"QPU_DEVICE_REQUIRED"}),
            ("Supplier: Example; hardware: Device 1; calibration date: 2026-11-14", {"QPU_PROVIDER_REQUIRED", "QPU_DEVICE_REQUIRED"}),
            ("calibration date: 2026-11-14; notes: test", {"QPU_PROVIDER_REQUIRED", "QPU_DEVICE_REQUIRED"}),
            ("Example; device: Device 1; calibration date: 2026-11-14", {"QPU_PROVIDER_REQUIRED"}),
            ("Provider: A; Provider: B; device: Device 1; calibration date: 2026-11-14", {"QPU_PROVIDER_REQUIRED"}),
            ("Provider: Example; device: Device 1; calibration date: 2026-11-14; calibration date: 2026-11-15", {"QPU_DATE_REQUIRED"}),
            ("Provider: Example; device: Device 1; calibration date: 2026-11-14; run date: 2026-02-30", {"QPU_DATE_REQUIRED"}),
            ("Acme; QuantumOne", {"QPU_DATE_REQUIRED"}),
            ("Acme; QuantumOne; unknown", {"QPU_DATE_REQUIRED"}),
            ("Provider: <name>; device: <name>; calibration date: <YYYY-MM-DD>", {"QPU_PROVIDER_REQUIRED", "QPU_DEVICE_REQUIRED", "QPU_DATE_REQUIRED"}),
        ):
            with self.subTest(value=value):
                text = report_text(verdict="helpful-in-project", execution="physical QPU").replace(labelled, value)
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=text)
                self.assertEqual(expected_codes, self.codes())

        for valid_value in (
            "Acme; QuantumOne; 2026-11-14",
            "AWS Braket; arn:aws:braket:us-east-1::device/qpu/ionq/Aria-1; 2026-11-14",
            "Provider: AWS Braket; device: arn:aws:braket:us-east-1::device/qpu/ionq/Aria-1; calibration date: 2026-11-14",
            "Provider: Example; device: Device 1; run date: 2026-11-14",
            "Provider: Example; device: Device 1; device/calibration date: `2026-11-14`",
            "Provider: Example; device: Device 1; calibration date: 2026-11-14; run date: 2026-11-15",
            "Provider: Example; device: Device 1; calibration date: unknown; run date: 2026-11-15",
            "\n  - Provider: Example\n  - device: Device 1\n  - calibration date: 2026-11-14",
        ):
            with self.subTest(valid_value=valid_value):
                text = report_text(verdict="helpful-in-project", execution="physical QPU").replace(labelled, valid_value)
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=text)
                self.assertValid()

    def test_qpu_failed_inconclusive_and_planned_rules(self):
        # Planned QPU allows unknown/omitted calibration date and unknown timing/cost.
        for planned_provider in (
            "Provider: Example; device: Device 1; calibration date: unknown",
            "Provider: Example; device: Device 1",
            "Acme; QuantumOne",
            "Acme; QuantumOne; unknown",
        ):
            with self.subTest(planned_provider=planned_provider):
                text = report_text(verdict="planned", execution="physical QPU").replace(
                    "Provider: Example; device: Device 1; calibration date: 2026-11-14",
                    planned_provider,
                )
                self.use_report(verdict="planned", execution="physical QPU", text=text)
                self.assertValid()

        # Planned QPU still rejects malformed non-unknown calibration dates.
        bad_planned = report_text(verdict="planned", execution="physical QPU").replace(
            "calibration date: 2026-11-14",
            "calibration date: 2026-02-30",
        )
        self.use_report(verdict="planned", execution="physical QPU", text=bad_planned)
        self.assertEqual(["QPU_DATE_REQUIRED"], [issue.code for issue in self.validate()])

        # Failed physical QPU allows unknown timing/cost, but still requires calibration/run date.
        failed_qpu = (
            report_text(verdict="failed", execution="physical QPU")
            .replace("- **Execution outcome:** unknown", "- **Execution outcome:** Job aborted at runtime; provider log saved.")
            .replace("- **Limitations:** unknown", "- **Limitations:** Hardware timeout prevented measurement.")
        )
        self.use_report(verdict="failed", execution="physical QPU", text=failed_qpu)
        self.assertValid()

        failed_no_date = failed_qpu.replace("calibration date: 2026-11-14", "calibration date: unknown")
        self.use_report(verdict="failed", execution="physical QPU", text=failed_no_date)
        self.assertEqual(["QPU_DATE_REQUIRED"], [issue.code for issue in self.validate()])

        # Inconclusive physical QPU still requires concrete timing, queue time, cost, and calibration date.
        inconclusive_qpu = (
            report_text(verdict="inconclusive", execution="physical QPU")
            .replace("- **Execution outcome:** unknown", "- **Execution outcome:** Job completed with high variance.")
            .replace("- **Limitations:** unknown", "- **Limitations:** Sample size insufficient to decide.")
        )
        self.use_report(verdict="inconclusive", execution="physical QPU", text=inconclusive_qpu)
        self.assertValid()

        inconclusive_no_cost = inconclusive_qpu.replace("| Compute or provider cost | 1 USD |", "| Compute or provider cost | unknown |")
        self.use_report(verdict="inconclusive", execution="physical QPU", text=inconclusive_no_cost)
        self.assertEqual(["QPU_COST_REQUIRED"], [issue.code for issue in self.validate()])

    def test_qpu_shots_and_annealing_reads_detection(self):
        base = report_text(verdict="helpful-in-project", execution="physical QPU")
        old = "- **Circuit details:** Depth 4; two-qubit gates; shots: 1024"
        valid_circuits = (
            "Depth 4; shots: 1024",
            "Depth 4; 1024 shots",
            "Depth 4; 1,024 shots per circuit",
            "Depth 4; shots=1_000",
            "Depth 4; shots = 1024",
            "Depth 4; shots per circuit: 512",
            "Depth 4; shots/circuit: 512",
            "Depth 4; `shots: 1024`",
            "Depth 4; `shots` = 1024",
            "Depth 4; `shots`: 1024",
            "Depth 4; shot count: 1024",
            "Depth 4; shots: 1e4",
            "Depth 4; 1e4 shots",
            "Depth 4; 1 shot",
            "Depth 4; 1024-shot sampling",
            "QUBO embedding; reads: 500",
            "QUBO embedding; 500 reads",
            "QUBO embedding; num_reads: 2,000",
            "QUBO embedding; num_reads = 1000",
            "QUBO embedding; `num_reads` = 1000",
            "QUBO embedding; read count: 500",
            "QUBO embedding; 1 read",
        )
        for circuit in valid_circuits:
            with self.subTest(valid_circuit=circuit):
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old, f"- **Circuit details:** {circuit}"),
                )
                self.assertValid()

        invalid_circuits = (
            "Depth 4; shots: 0",
            "Depth 4; 0 shots",
            "Depth 4; shots: -100",
            "Depth 4; -100 shots",
            "Depth 4; shots: 1.5",
            "Depth 4; 0.5 shots",
            "Depth 4; 1,5 shots",
            "Depth 4; 0,5 shots",
            "Depth 4; -1,5 shots",
            "Depth 4; shots: 1e-4",
            "Depth 4; shots: 0e4",
            "Depth 4; 1.5e4 shots",
            "Depth 4; shots: 10ms",
            "Depth 4; shots: 1,5",
            "Depth 4; snapshots: 10",
            "Depth 4; threads: 8",
            "QUBO embedding; reads: 0",
            "QUBO embedding; num_reads: -5",
            "QUBO embedding; read 5 files",
        )
        for circuit in invalid_circuits:
            with self.subTest(invalid_circuit=circuit):
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old, f"- **Circuit details:** {circuit}"),
                )
                self.assertEqual(["QPU_SHOTS_REQUIRED"], [issue.code for issue in self.validate()])

    def test_qpu_queue_time_detection_accuracy(self):
        base = report_text(verdict="helpful-in-project", execution="physical QPU")
        old_row = "| Wall-clock time (include queue time) | 1.0 s; queue: 2.0 s | 1.0 s | <= 1.0 s | Synthetic timing |"
        valid_pairs = (
            ("1.0 s; queue: 2.0 s", "Synthetic timing"),
            ("1.0 s; queue time: 0 s", "Synthetic timing"),
            ("3.0 s (including 2.0 s queue time)", "Synthetic timing"),
            ("16 min (15 min in queue)", "Synthetic timing"),
            ("46 s; queued: 45s", "Synthetic timing"),
            ("13 s; queued for 12 s", "Synthetic timing"),
            ("1.3 s; queueing: 300 ms", "Synthetic timing"),
            ("1.3 s; queuing: 300 ms", "Synthetic timing"),
            ("1.3 s; queue=2.0s", "Synthetic timing"),
            ("2.0 min; queue: ~1.5 min", "Synthetic timing"),
            ("1.2 s; queue: < 1 s", "Synthetic timing"),
            ("00:03:00; queue: 00:02:15", "Synthetic timing"),
            ("00:03:00; queue: 00:02:15.", "Synthetic timing"),
            ("3.0 s total", "Includes queue time: 02:15."),
            ("1.0 s; `queue`: 2.0 s", "Synthetic timing"),
            ("1.0 s; queue wait: 2.0 s", "Synthetic timing"),
            ("1.0 s; queue wait time: 2.0 s", "Synthetic timing"),
            ("1.0 s; queue delay: 2.0 s", "Synthetic timing"),
            ("16 min (15 min in the queue)", "Synthetic timing"),
            ("3.0 s total", "Includes 2.0 s queue time"),
        )
        for quantum_val, notes_val in valid_pairs:
            with self.subTest(valid_quantum=quantum_val, notes=notes_val):
                new_row = f"| Wall-clock time (include queue time) | {quantum_val} | 1.0 s | <= 1.0 s | {notes_val} |"
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_row, new_row),
                )
                self.assertValid()

        invalid_pairs = (
            ("1.0 s; waiting 2.0 s", "Synthetic timing"),
            ("1.0 s; queue: 5", "Synthetic timing"),
            ("1.0 s; queue: 5 jobs", "Synthetic timing"),
            ("1.0 s; queue position: 3", "Synthetic timing"),
            ("1.0 s; queue: 2026-11-14", "Synthetic timing"),
            ("1.0 s; queue: -2.0 s", "Synthetic timing"),
            ("1.0 s; -2.0 s queue", "Synthetic timing"),
            ("1.0 s; 1,5 s queue", "Synthetic timing"),
            ("1.0 s; 0,5 s queue", "Synthetic timing"),
            ("10 s queue time unknown", "Synthetic timing"),
            ("10 s queue: unknown", "Synthetic timing"),
            ("10 s queue time: N/A", "Synthetic timing"),
            ("10 s queue wait time: unknown", "Synthetic timing"),
            ("10 s queue excluded", "Synthetic timing"),
            ("1.0 s; queue: 1.2.3 s", "Synthetic timing"),
            ("1.0 s; queue: 99:99", "Synthetic timing"),
            ("1.0 s; queue: unknown", "Synthetic timing"),
            ("1.0 s", "queue time not recorded"),
        )
        for quantum_val, notes_val in invalid_pairs:
            with self.subTest(invalid_quantum=quantum_val, notes=notes_val):
                new_row = f"| Wall-clock time (include queue time) | {quantum_val} | 1.0 s | <= 1.0 s | {notes_val} |"
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_row, new_row),
                )
                self.assertEqual(["QPU_QUEUE_REQUIRED"], [issue.code for issue in self.validate()])

    def test_classical_gpu_simulation_requires_concrete_hardware_details(self):
        base = report_text(verdict="planned", execution="classical GPU simulation")
        old = "- **Provider, device, and device/calibration date:** Local workstation; NVIDIA RTX 4090 (24 GB); N/A"
        for bad_hw in (
            "N/A",
            "`N/A`",
            "unknown",
            "<gpu>",
            "Provider: Local; device: N/A; calibration date: N/A",
            "Provider: Local; device: unknown",
            "Local workstation; unknown; N/A",
            "Local workstation; N/A",
            "Provider: AWS",
            "\n  - Provider: Local\n  - device: N/A",
        ):
            with self.subTest(bad_hw=bad_hw):
                self.use_report(
                    verdict="planned",
                    execution="classical GPU simulation",
                    text=base.replace(old, f"- **Provider, device, and device/calibration date:** {bad_hw}"),
                )
                self.assertEqual(["GPU_HARDWARE_REQUIRED"], [issue.code for issue in self.validate()])

        for good_hw in (
            "Local workstation; NVIDIA RTX 4090 (24 GB); N/A",
            "Local workstation; NVIDIA RTX 4090; CUDA: 12.4",
            "GPU model: NVIDIA RTX 4090",
            "Provider: Local; device: AMD Instinct MI300X; calibration date: N/A",
            "Provider: Cloud; gpu: NVIDIA A100 80GB",
            "Provider: Local; device: NVIDIA A100 80GB; CUDA: 12.4",
            "NVIDIA H100 80GB (CUDA 12.4)",
            "\n  - Provider: Local\n  - device: NVIDIA A100 80GB",
        ):
            with self.subTest(good_hw=good_hw):
                self.use_report(
                    verdict="planned",
                    execution="classical GPU simulation",
                    text=base.replace(old, f"- **Provider, device, and device/calibration date:** {good_hw}"),
                )
                self.assertValid()

    def test_markdown_escaped_pipes_fenced_blocks_subbullets_multiline_and_bold_labels(self):
        # Escaped pipes / Dirac notation in both report table and index table.
        text = report_text(verdict="helpful-in-project").replace(
            "| Task quality / validity | measured | valid | >= valid | Synthetic evidence |",
            r"| Task quality / validity | $\langle \psi \| H \| \psi \rangle = -1.137$ | -1.137 | error <= 1e-3 | Prepared \|0\rangle state |",
        )
        # Colon-outside-bold convention and multi-line Artifacts + non-schema bullets + indented sub-bullets.
        text = text.replace("- **ID:** case-1", "- **ID**: case-1")
        text = text.replace(
            "- **Artifacts:** Synthetic local artifacts recorded.",
            "- **Artifacts:**\n  - **ID:** artifact-001\n  - **Code:** `scripts/run.py`\n  - **Logs:** `results/out.json`\n- **Note:** Extra prose bullet.\n- **Note:** Second prose bullet.",
        )
        # Indented code block under Reproduction command / notebook.
        text = text.replace(
            "- **Reproduction command / notebook:** python synthetic_example.py",
            "- **Reproduction command / notebook:**\n  ```sh\n  python3 synthetic_example.py --seed 42\n  ```",
        )
        # Top-level fenced code blocks (backticks and tildes) with fake headings, fields, and tables.
        text += (
            "\n```markdown\n"
            "## Results\n"
            "- **ID:** fake-id\n"
            "| Broken | Row\n"
            "```\n\n"
            "~~~text\n"
            "## Record\n"
            "- **Verdict:** bogus\n"
            "~~~\n"
        )
        # Auxiliary Markdown table inside Baseline and measurements.
        text = text.replace(
            "| Metric | Quantum result |",
            "| Solver | Hardware | Budget |\n| --- | --- | --- |\n| OR-Tools 9.10 | 8-core CPU | 60 s |\n\n| Metric | Quantum result |",
        )
        self.write_report("case-1", text)
        idx = (
            index_text(
                index_row(
                    "case-1",
                    verdict="helpful-in-project",
                    question=r"Does \|0\rangle initialization improve energy?",
                )
            )
            + "\n| Status | Count |\n| --- | --- |\n| helpful-in-project | 1 |\n"
            + "\n```markdown\n| ID | Project | Question | Execution | Verdict | Report |\n| broken\n```\n"
        )
        self.index.write_text(idx, encoding="utf-8")
        self.assertValid()

        # Multi-line Artifacts containing only unknown or empty list markers must still fail on positive verdicts.
        for bad_sub in ("  - unknown", "  *", "  +", "  1."):
            with self.subTest(bad_sub=bad_sub):
                bad_artifacts = report_text(verdict="helpful-in-project").replace(
                    "- **Artifacts:** Synthetic local artifacts recorded.",
                    f"- **Artifacts:**\n{bad_sub}",
                )
                self.use_report(verdict="helpful-in-project", text=bad_artifacts)
                self.assertEqual(["MISSING_ARTIFACTS"], [issue.code for issue in self.validate()])

        # 4-space indented literal fence inside a top-level code fence must NOT prematurely close it.
        nested_indent_fence = report_text() + "\n```markdown\n    ```\n```\n## Record\n"
        self.use_report(text=nested_indent_fence)
        self.assertEqual(["DUPLICATE_SECTION"], [issue.code for issue in self.validate()])

        # 4-space indented code block containing ``` outside any field must NOT open a fence.
        indented_code_block = report_text().replace("## Results", "    ```markdown\n\n## Results")
        self.use_report(text=indented_code_block)
        self.assertValid()

        # Narrow GFM separator rows (e.g. Prettier-formatted `| -- |` or `| - |`) are accepted.
        self.write_report("case-1", report_text().replace("| --- | --- | --- | --- | --- |", "| - | -- | :- | -: | :-: |"))
        self.index.write_text(
            index_text(index_row("case-1")).replace(
                "| --- | --- | --- | --- | --- | --- |",
                "| -- | ------- | -------- | --------- | ------- | ------ |",
            ),
            encoding="utf-8",
        )
        self.assertValid()

    def test_structural_parser_wrong_section_separators_unterminated_rows_and_index_order(self):
        # Schema field placed in the wrong section.
        misplaced = report_text().replace(
            "- **Project task:** Validate a synthetic parser fixture.\n",
            "",
        ).replace(
            "## Results\n",
            "## Results\n\n- **Project task:** Validate a synthetic parser fixture.\n",
        )
        self.use_report(text=misplaced)
        self.assertEqual(["WRONG_SECTION"], [issue.code for issue in self.validate()])

        # Missing baseline table separator row.
        no_sep = report_text().replace("| --- | --- | --- | --- | --- |\n", "")
        self.use_report(text=no_sep)
        self.assertIn("INVALID_METRIC_ROW", self.codes())

        # Wrong column count on baseline table separator row.
        bad_sep = report_text().replace("| --- | --- | --- | --- | --- |", "| --- | --- | --- |")
        self.use_report(text=bad_sep)
        self.assertIn("INVALID_METRIC_ROW", self.codes())

        # Unterminated metric row (including ending with escaped pipe).
        for broken in (
            "| Task quality / validity | unknown | valid | >= valid | Synthetic evidence",
            r"| Task quality / validity | unknown | valid | >= valid | Synthetic \|",
        ):
            with self.subTest(broken=broken):
                text = report_text().replace(
                    "| Task quality / validity | unknown | valid | >= valid | Synthetic evidence |",
                    broken,
                )
                self.use_report(text=text)
                self.assertIn("INVALID_METRIC_ROW", self.codes())

        # Index row preceding index header, missing index separator, wrong separator column count.
        self.use_report()
        self.index.write_text(
            "# Experiment index\n\n"
            + index_row("case-1") + "\n\n"
            + "| ID | Project | Question | Execution | Verdict | Report |\n"
            + "| --- | --- | --- | --- | --- | --- |\n"
            + index_row("case-1") + "\n",
            encoding="utf-8",
        )
        self.assertIn("INVALID_INDEX_ROW", self.codes())

        self.index.write_text(
            "# Experiment index\n\n"
            + "| ID | Project | Question | Execution | Verdict | Report |\n"
            + index_row("case-1") + "\n",
            encoding="utf-8",
        )
        self.assertIn("INVALID_INDEX_ROW", self.codes())

        self.index.write_text(
            "# Experiment index\n\n"
            + "| ID | Project | Question | Execution | Verdict | Report |\n"
            + "| --- | --- | --- |\n"
            + index_row("case-1") + "\n",
            encoding="utf-8",
        )
        self.assertIn("INVALID_INDEX_ROW", self.codes())

    def test_index_header_missing_and_duplicate_and_missing_index_no_cascade(self):
        self.write_report("case-1")

        # Missing EXPERIMENTS.md should report only MISSING_INDEX (no cascading MISSING_INDEX_ROW/MISSING_PLACEHOLDER).
        self.index.unlink()
        self.assertEqual(["MISSING_INDEX"], [issue.code for issue in self.validate()])

        # Missing index header should report only MISSING_INDEX_HEADER (no cascading MISSING_INDEX_ROW/MISSING_PLACEHOLDER).
        self.index.write_text("# Experiment index\n\nNo table here.\n", encoding="utf-8")
        self.assertEqual(["MISSING_INDEX_HEADER"], [issue.code for issue in self.validate()])

        # Duplicate index header produces DUPLICATE_INDEX_HEADER.
        dup_idx = (
            index_text(index_row("case-1"))
            + "\n| ID | Project | Question | Execution | Verdict | Report |\n"
            + "| --- | --- | --- | --- | --- | --- |\n"
        )
        self.index.write_text(dup_idx, encoding="utf-8")
        self.assertEqual(["DUPLICATE_INDEX_HEADER"], [issue.code for issue in self.validate()])

    def test_read_error_and_unsafe_index_and_non_regular_files(self):
        # Invalid UTF-8 in EXPERIMENTS.md -> READ_ERROR without cascading index errors.
        self.index.write_bytes(b"\xff\xfe\x00invalid utf-8")
        self.assertEqual(["READ_ERROR"], [issue.code for issue in self.validate()])

        # Invalid UTF-8 in report file -> READ_ERROR without cascading missing-field errors.
        self.index.write_text(index_text(), encoding="utf-8")
        (self.experiments / "bad.md").write_bytes(b"\xff\xfe\x00")
        self.assertEqual(["READ_ERROR"], [issue.code for issue in self.validate()])
        (self.experiments / "bad.md").unlink()

        # Directory at experiments/subdir.md -> UNSAFE_REPORT_PATH with accurate message (not symlink).
        subdir = self.experiments / "subdir.md"
        subdir.mkdir()
        issues = self.validate()
        self.assertEqual(["UNSAFE_REPORT_PATH"], [issue.code for issue in issues])
        self.assertIn("directory", issues[0].message)
        self.assertNotIn("symlink", issues[0].message)
        subdir.rmdir()

        # Named pipe (FIFO) at experiments/pipe.md -> UNSAFE_REPORT_PATH without blocking/reading.
        if hasattr(os, "mkfifo"):
            fifo = self.experiments / "pipe.md"
            try:
                os.mkfifo(fifo)
            except OSError:
                fifo = None
            if fifo is not None:
                try:
                    issues = self.validate()
                    self.assertEqual(["UNSAFE_REPORT_PATH"], [issue.code for issue in issues])
                    self.assertNotIn("symlink", issues[0].message)
                finally:
                    fifo.unlink()

        # Regular file at experiments -> UNSAFE_REPORT_PATH with accurate message.
        self.experiments.rmdir()
        self.experiments.write_text("not a directory", encoding="utf-8")
        issues = self.validate()
        self.assertEqual(["UNSAFE_REPORT_PATH"], [issue.code for issue in issues])
        self.assertIn("regular file", issues[0].message)
        self.experiments.unlink()
        self.experiments.mkdir()

        # Directory at EXPERIMENTS.md -> UNSAFE_INDEX_PATH without cascading errors.
        self.index.unlink()
        self.index.mkdir()
        issues = self.validate()
        self.assertEqual(["UNSAFE_INDEX_PATH"], [issue.code for issue in issues])
        self.assertIn("directory", issues[0].message)
        self.index.rmdir()

        # Symlink at EXPERIMENTS.md -> UNSAFE_INDEX_PATH without cascading errors.
        outside = self.base / "outside_index.md"
        outside.write_text(index_text(), encoding="utf-8")
        try:
            self.index.symlink_to(outside)
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        issues = self.validate()
        self.assertEqual(["UNSAFE_INDEX_PATH"], [issue.code for issue in issues])
        self.assertIn("symlink", issues[0].message)

    def test_invalid_roots_nonexistent_file_and_symlink_loop(self):
        missing_root = self.base / "does-not-exist"
        issues = validate_repository(missing_root)
        self.assertEqual(["INVALID_ROOT"], [issue.code for issue in issues])
        self.assertEqual(["."], [issue.path for issue in issues])

        file_root = self.base / "not-a-dir.txt"
        file_root.write_text("hello", encoding="utf-8")
        issues = validate_repository(file_root)
        self.assertEqual(["INVALID_ROOT"], [issue.code for issue in issues])

        loop = self.base / "root-loop"
        try:
            loop.symlink_to("root-loop")
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        first = validate_repository(loop)
        second = validate_repository(loop)
        self.assertEqual(first, second)
        self.assertEqual(["."], [issue.path for issue in first])
        self.assertEqual(["INVALID_ROOT"], [issue.code for issue in first])

    def test_blank_ids_do_not_emit_duplicate_id_and_duplicate_reports_do_not_corrupt_valid_index(self):
        # Two reports with blank IDs must NOT emit DUPLICATE_REPORT_ID: ''.
        blank1 = report_text("first").replace("- **ID:** first", "- **ID:**")
        blank2 = report_text("second").replace("- **ID:** second", "- **ID:**")
        self.write_report("first", blank1)
        self.write_report("second", blank2)
        self.index.write_text(index_text(), encoding="utf-8")
        codes = self.codes()
        self.assertIn("MISSING_FIELD", codes)
        self.assertNotIn("DUPLICATE_REPORT_ID", codes)

        # Two index rows with blank IDs must NOT emit DUPLICATE_INDEX_ID or ORPHAN_INDEX_ROW.
        (self.experiments / "first.md").unlink()
        (self.experiments / "second.md").unlink()
        self.index.write_text(
            index_text(
                "| | Project | First question | ideal simulator | planned | [a](experiments/a.md) |",
                "| | Project | Second question | ideal simulator | planned | [b](experiments/b.md) |",
            ),
            encoding="utf-8",
        )
        blank_index_codes = self.codes()
        self.assertIn("INVALID_INDEX_ROW", blank_index_codes)
        self.assertNotIn("DUPLICATE_INDEX_ID", blank_index_codes)
        self.assertNotIn("ORPHAN_INDEX_ROW", blank_index_codes)

        # Test duplicate report IDs where rogue file sorts before valid file.
        self.write_report("aaa-copy", report_text("case-1", verdict="failed").replace(
            "- **Execution outcome:** unknown", "- **Execution outcome:** Failed copy."
        ).replace(
            "- **Limitations:** unknown", "- **Limitations:** Rogue copy."
        ))
        self.write_report("case-1", report_text("case-1", verdict="planned"))
        self.index.write_text(index_text(index_row("case-1", verdict="planned")), encoding="utf-8")
        issues = self.validate()
        codes = {issue.code for issue in issues}
        self.assertIn("FILENAME_ID_MISMATCH", codes)
        self.assertIn("DUPLICATE_REPORT_ID", codes)
        # Valid index row for case-1 must NOT get corrupted with INDEX_LINK_MISMATCH or INDEX_FIELD_MISMATCH.
        self.assertNotIn("INDEX_LINK_MISMATCH", codes)
        self.assertNotIn("INDEX_FIELD_MISMATCH", codes)

    def test_filename_and_cross_report_duplicate_ids(self):
        self.write_report("actual", report_text("different"))
        self.index.write_text(index_text(index_row("different", target="experiments/actual.md")), encoding="utf-8")
        self.assertIn("FILENAME_ID_MISMATCH", self.codes())
        self.write_report("actual", report_text("same"))
        self.write_report("other", report_text("same"))
        self.index.write_text(index_text(index_row("same", target="experiments/actual.md")), encoding="utf-8")
        self.assertIn("DUPLICATE_REPORT_ID", self.codes())

    def test_missing_duplicate_and_orphan_index_rows(self):
        self.use_report()
        self.index.write_text(index_text().replace(PLACEHOLDER + "\n", ""), encoding="utf-8")
        self.assertIn("MISSING_INDEX_ROW", self.codes())
        row = index_row("case-1")
        self.index.write_text(index_text(row, row), encoding="utf-8")
        codes = self.codes()
        self.assertIn("DUPLICATE_INDEX_ROW", codes)
        self.assertIn("DUPLICATE_INDEX_ID", codes)
        self.index.write_text(index_text(index_row("orphan")), encoding="utf-8")
        self.assertIn("ORPHAN_INDEX_ROW", self.codes())

    def test_index_field_and_link_mismatches(self):
        cases = (
            (index_row("case-1", project="Wrong"), "INDEX_FIELD_MISMATCH"),
            (index_row("case-1", execution="noisy simulator"), "INDEX_FIELD_MISMATCH"),
            (index_row("case-1", verdict="failed"), "INDEX_FIELD_MISMATCH"),
            (index_row("case-1", target="experiments/other.md"), "INDEX_LINK_MISMATCH"),
            (index_row("case-1").replace("[case-1]", "[wrong]"), "INDEX_LINK_MISMATCH"),
        )
        for row, expected in cases:
            with self.subTest(expected=expected, row=row):
                self.use_report()
                self.index.write_text(index_text(row), encoding="utf-8")
                self.assertIn(expected, self.codes())

    def test_github_compatible_local_report_links_and_titles(self):
        self.use_report()
        # Valid links including optional quoted Markdown link titles (with escaped quotes) and ./ prefix.
        for valid_cell in (
            "[case-1](experiments/case-1.md)",
            "[case-1](./experiments/case-1.md)",
            '[case-1](experiments/case-1.md "Case 1 report")',
            '[case-1](experiments/case-1.md "Case \\"1\\" report")',
            "[case-1](experiments/case-1.md 'Case 1 report')",
            "[case-1](experiments/case-1.md 'Case \\'1\\' report')",
        ):
            with self.subTest(valid_cell=valid_cell):
                self.index.write_text(index_text(index_row("case-1", report_cell=valid_cell)), encoding="utf-8")
                self.assertValid()

        # Invalid report links (no duplicate INVALID_REPORT_LINK diagnostics).
        invalid_cells = (
            ("experiments/case-1.md", "INVALID_REPORT_LINK"),
            ("[case-1](<experiments/case-1.md>)", "INVALID_REPORT_LINK"),
            (r"[case-1](experiments\case-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments%5ccase-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments%5Ccase-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments%2Fcase-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments%2fcase-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments/case%7f.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments/case 1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments/../experiments/case-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments/%2e%2e/experiments/case-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments//case-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](https://example.com/experiments/case-1.md)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments/case-1.md#record)", "INVALID_REPORT_LINK"),
            ("[case-1](experiments/case-1.md?raw=1)", "INVALID_REPORT_LINK"),
            ('[case-1](experiments/case-1.md "unclosed)', "INVALID_REPORT_LINK"),
            ('[case-1](experiments/case-1.md "unclosed\\")', "INVALID_REPORT_LINK"),
            ("[case-1](../repo/experiments/case-1.md)", "REPORT_PATH_ESCAPE"),
            ("[case-1](%2e%2e/outside.md)", "REPORT_PATH_ESCAPE"),
            ("[case-1](/experiments/case-1.md)", "REPORT_PATH_ESCAPE"),
        )
        for bad_cell, expected in invalid_cells:
            with self.subTest(bad_cell=bad_cell, expected=expected):
                self.index.write_text(index_text(index_row("case-1", report_cell=bad_cell)), encoding="utf-8")
                issues = self.validate()
                self.assertEqual([expected], [issue.code for issue in issues])

        # Symlink shortcuts inside root (root-level or non-.md inside experiments/) must not pass.
        shortcut = self.root / "shortcut"
        alias_txt = self.experiments / "alias.txt"
        try:
            shortcut.symlink_to(self.experiments / "case-1.md")
            alias_txt.symlink_to(self.experiments / "case-1.md")
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        for target in ("shortcut", "experiments/alias.txt"):
            with self.subTest(symlink_target=target):
                self.index.write_text(index_text(index_row("case-1", target=target)), encoding="utf-8")
                issues = self.validate()
                self.assertEqual(["UNSAFE_REPORT_PATH"], [issue.code for issue in issues])

    def test_empty_index_question_is_rejected_without_long_text_comparison(self):
        self.use_report()
        self.index.write_text(index_text(index_row("case-1", question="Different wording")), encoding="utf-8")
        self.assertValid()
        for bad_question in ("", "unknown", "`unknown`", "N/A", "—", "``", "<question>"):
            with self.subTest(bad_question=bad_question):
                self.index.write_text(index_text(index_row("case-1", question=bad_question)), encoding="utf-8")
                self.assertEqual(["EMPTY_INDEX_QUESTION"], [issue.code for issue in self.validate()])

    def test_placeholder_cannot_be_mixed_with_real_reports(self):
        self.use_report()
        self.index.write_text(index_text(PLACEHOLDER, index_row("case-1")), encoding="utf-8")
        self.assertIn("PLACEHOLDER_WITH_REPORTS", self.codes())

    def test_linked_or_backticked_emdash_cannot_impersonate_exact_placeholder(self):
        fakes = (
            "| — | — | No experiment runs recorded | — | — | [—](—) |",
            "| `—` | — | No experiment runs recorded | — | — | — |",
            PLACEHOLDER.replace("No experiment runs recorded", "Different placeholder text"),
        )
        for fake in fakes:
            with self.subTest(fake=fake):
                self.index.write_text(index_text(fake), encoding="utf-8")
                codes = self.codes()
                self.assertIn("INVALID_PLACEHOLDER", codes)
                self.assertIn("ORPHAN_INDEX_ROW", codes)

    def test_index_link_escaping_explicit_root_is_rejected(self):
        self.use_report()
        outside = self.base / "outside.md"
        outside.write_text(report_text("case-1"), encoding="utf-8")
        self.index.write_text(index_text(index_row("case-1", target="../outside.md")), encoding="utf-8")
        self.assertIn("REPORT_PATH_ESCAPE", self.codes())

    def test_direct_validate_index_guards_against_report_symlink_loop_and_relative_paths(self):
        # Direct validate_index with a relative report path when CWD != root must still resolve cleanly.
        self.write_report("case-1")
        rel_report = ExperimentReport(
            Path("experiments/case-1.md"),
            {
                "ID": FieldValue("case-1", 5),
                "Project": FieldValue("Project", 7),
                "Execution type": FieldValue("ideal simulator", 22),
                "Verdict": FieldValue("planned", 11),
            },
            {"Record": 3},
            (),
        )
        entry = IndexEntry("case-1", "Project", "Q", "ideal simulator", "planned", "experiments/case-1.md", 5)
        self.assertEqual([], validate_index(self.index, [entry], [rel_report], self.root))

        loop = self.experiments / "loop.md"
        try:
            loop.symlink_to("loop.md")
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        fake_report = ExperimentReport(
            loop,
            {
                "ID": FieldValue("case-1", 5),
                "Project": FieldValue("Project", 7),
                "Execution type": FieldValue("ideal simulator", 22),
                "Verdict": FieldValue("planned", 11),
            },
            {"Record": 3},
            (),
        )
        issues = validate_index(self.index, [entry], [fake_report], self.root)
        self.assertEqual(["UNSAFE_REPORT_PATH"], [issue.code for issue in issues])

    def test_report_named_experiments_retains_full_diagnostic_path(self):
        self.use_report(
            "EXPERIMENTS",
            text=report_text("EXPERIMENTS").replace("**Verdict:** planned", "**Verdict:** invalid"),
        )
        issues = self.validate()
        self.assertIn(
            "experiments/EXPERIMENTS.md",
            {issue.path for issue in issues if issue.code == "INVALID_VERDICT"},
        )
        self.assertNotIn(
            "EXPERIMENTS.md",
            {issue.path for issue in issues if issue.code == "INVALID_VERDICT"},
        )

    def test_report_symlink_escaping_explicit_root_is_not_read(self):
        outside = self.base / "outside.md"
        outside.write_text(report_text("case-1"), encoding="utf-8")
        try:
            (self.experiments / "case-1.md").symlink_to(outside)
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        self.index.write_text(index_text(index_row("case-1")), encoding="utf-8")
        codes = self.codes()
        self.assertIn("UNSAFE_REPORT_PATH", codes)
        self.assertNotIn("REPORT_PATH_ESCAPE", codes)

    def test_unreadable_experiments_dir_symlink_experiments_and_uppercase_md(self):
        # Uppercase .MD file is ignored consistently across platforms.
        (self.experiments / "case-1.MD").write_text(report_text("case-1"), encoding="utf-8")
        self.index.write_text(index_text(index_row("case-1", target="experiments/case-1.MD")), encoding="utf-8")
        self.assertIn("ORPHAN_INDEX_ROW", self.codes())
        (self.experiments / "case-1.MD").unlink()

        # Unreadable experiments/ directory must report READ_ERROR (never silent exit 0 or ORPHAN cascades).
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            (self.experiments / "broken.md").write_text("# totally broken\n", encoding="utf-8")
            self.index.write_text(index_text(), encoding="utf-8")
            os.chmod(self.experiments, 0o000)
            try:
                self.assertEqual(["READ_ERROR"], [issue.code for issue in self.validate()])
                self.index.write_text(index_text(index_row("broken")), encoding="utf-8")
                self.assertEqual(["READ_ERROR"], [issue.code for issue in self.validate()])
            finally:
                os.chmod(self.experiments, 0o700)
            (self.experiments / "broken.md").unlink()

        # Symlinked experiments/ directory emits UNSAFE_REPORT_PATH without cascading index errors.
        real_dir = self.base / "external_experiments"
        real_dir.mkdir()
        self.experiments.rmdir()
        try:
            self.experiments.symlink_to(real_dir)
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        self.index.write_text(index_text(index_row("case-1")), encoding="utf-8")
        self.assertEqual(["UNSAFE_REPORT_PATH"], [issue.code for issue in self.validate()])

    def test_formatted_labels_in_qpu_gpu_shots_and_queue(self):
        labelled_qpu = "Provider: Example; device: Device 1; calibration date: 2026-11-14"
        # Formatted placeholder bypasses must be rejected on planned physical QPU.
        for bad_qpu in (
            "\n  - **Provider:** unknown\n  - **device:** N/A",
            "`Provider: unknown`; `device: N/A`",
            "*Provider:* unknown; *device:* N/A",
            "Provider: **unknown**; device: *N/A*",
        ):
            with self.subTest(bad_qpu=bad_qpu):
                text = report_text(verdict="planned", execution="physical QPU").replace(labelled_qpu, bad_qpu)
                self.use_report(verdict="planned", execution="physical QPU", text=text)
                self.assertEqual({"QPU_PROVIDER_REQUIRED", "QPU_DEVICE_REQUIRED"}, self.codes())

        # Valid formatted executed physical QPU labels, shots, and queue time must pass.
        for good_qpu in (
            "\n  - **Provider:** Example\n  - **device:** Device 1\n  - **calibration date:** 2026-11-14",
            "\n  - **Provider**: Example\n  - **device**: Device 1\n  - **calibration date**: 2026-11-14",
            "`Provider`: Example; `device`: Device 1; `calibration date`: 2026-11-14",
            "*Provider:* Example; *device:* Device 1; *calibration date:* 2026-11-14",
        ):
            with self.subTest(good_qpu=good_qpu):
                text = (
                    report_text(verdict="helpful-in-project", execution="physical QPU")
                    .replace(labelled_qpu, good_qpu)
                    .replace("shots: 1024", "**Shots:** 1024")
                    .replace("1.0 s; queue: 2.0 s", "1.0 s; **queue:** 2.0 s")
                )
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=text)
                self.assertValid()

        bold_before = (
            report_text(verdict="helpful-in-project", execution="physical QPU")
            .replace("shots: 1024", "**1024** shots")
            .replace("1.0 s; queue: 2.0 s", "3.0 s; **2.0 s** queue time")
        )
        self.use_report(verdict="helpful-in-project", execution="physical QPU", text=bold_before)
        self.assertValid()

        # Formatted GPU placeholder bypass must be rejected.
        bad_gpu = report_text(verdict="planned", execution="classical GPU simulation").replace(
            "Local workstation; NVIDIA RTX 4090 (24 GB); N/A",
            "\n  - **Provider:** Local\n  - **device:** N/A",
        )
        self.use_report(verdict="planned", execution="classical GPU simulation", text=bad_gpu)
        self.assertEqual(["GPU_HARDWARE_REQUIRED"], [issue.code for issue in self.validate()])

    def test_regex_patterns_are_linear_on_large_non_matching_inputs(self):
        nested_backticks = " ".join("`" * k for k in range(1000, 0, -1)) + " a " + " ".join("`" * k for k in range(1, 1001))
        cases = (
            ("queue", lambda: ve._QUEUE_AFTER_PATTERN.search("queue" + " " * 50000 + "x")),
            ("shots", lambda: ve._SHOTS_AFTER_PLURAL_PATTERN.search("shots" + " " * 50000 + "x")),
            ("section", lambda: ve._SECTION_PATTERN.match("## a" + " " * 25000 + "##" + " " * 25000 + "x")),
            ("top_field", lambda: ve._TOP_FIELD_PATTERN.match("- **ID:** case-1" + " " * 50000 + "x")),
            ("nested_inline_code", lambda: ve._strip_all_inline_code(nested_backticks)),
        )
        for label, fn in cases:
            with self.subTest(pattern=label):
                t0 = time.process_time()
                result = fn()
                elapsed = time.process_time() - t0
                self.assertLess(elapsed, 2.0, f"{label} pattern took {elapsed:.3f}s")
                if label == "nested_inline_code":
                    self.assertNotEqual("a", result)

    def test_multi_label_gpu_hardware_and_unknown_label_placeholders(self):
        base = report_text(verdict="planned", execution="classical GPU simulation")
        old = "- **Provider, device, and device/calibration date:** Local workstation; NVIDIA RTX 4090 (24 GB); N/A"
        for good_hw in (
            "Provider: Local; hardware: Ubuntu workstation; GPU: NVIDIA RTX 4090 (24 GB)",
            "Hardware: Local workstation; GPU: NVIDIA A100 80GB; calibration date: N/A",
            "Processor: AMD EPYC 9654; GPU: NVIDIA H100 80GB",
            "Provider: Local; GPU: NVIDIA RTX 4090; hardware: Ubuntu 24.04",
        ):
            with self.subTest(good_hw=good_hw):
                self.use_report(
                    verdict="planned",
                    execution="classical GPU simulation",
                    text=base.replace(old, f"- **Provider, device, and device/calibration date:** {good_hw}"),
                )
                self.assertValid()

        for bad_hw in (
            "Supplier: Local; card: N/A",
            "Provider: Local; hardware: Ubuntu; GPU: N/A",
            "GPU: RTX 4090; GPU: A100",
        ):
            with self.subTest(bad_hw=bad_hw):
                self.use_report(
                    verdict="planned",
                    execution="classical GPU simulation",
                    text=base.replace(old, f"- **Provider, device, and device/calibration date:** {bad_hw}"),
                )
                self.assertEqual(["GPU_HARDWARE_REQUIRED"], [issue.code for issue in self.validate()])

    def test_qpu_shots_reads_and_queue_timing_regressions(self):
        base = report_text(verdict="helpful-in-project", execution="physical QPU")
        old_circuit = "- **Circuit details:** Depth 4; two-qubit gates; shots: 1024"
        for bad_circuit in (
            "Qubit 1 read-out error mitigation; depth 12",
            "Circuit reads 4 ancilla qubits; depth 12",
            "Step 1 reads the syndrome; depth 12",
            "Version 2 read from JSON; depth 12",
            "Sampler reads 100 constraints from QUBO",
            "Depth 4; one-shot 1-qubit readout",
        ):
            with self.subTest(bad_circuit=bad_circuit):
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_circuit, f"- **Circuit details:** {bad_circuit}"),
                )
                self.assertEqual(["QPU_SHOTS_REQUIRED"], [issue.code for issue in self.validate()])

        for good_circuit in (
            "Depth 4; shots (per circuit): 4096",
            "Depth 4; shots: ~1024",
            "QUBO; reads: 500",
        ):
            with self.subTest(good_circuit=good_circuit):
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_circuit, f"- **Circuit details:** {good_circuit}"),
                )
                self.assertValid()

        old_row = "| Wall-clock time (include queue time) | 1.0 s; queue: 2.0 s | 1.0 s | <= 1.0 s | Synthetic timing |"
        for bad_queue in (
            "10 s queue time (unknown)",
            "10 s queue time was unknown",
            "10 s queue time - unknown",
            "10 s queue time — N/A",
            "10 s total; Submitted to queue 3 times",
        ):
            with self.subTest(bad_queue=bad_queue):
                new_row = f"| Wall-clock time (include queue time) | {bad_queue} | 1.0 s | <= 1.0 s | Synthetic timing |"
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_row, new_row),
                )
                self.assertEqual(["QPU_QUEUE_REQUIRED"], [issue.code for issue in self.validate()])

        for good_queue in (
            "12 s; queue: 10-15 s",
            "12 s; queue: 10–15 s",
            "12 s; queue: 10 ± 2 s",
            "12 s; queue: 10 +/- 2 s",
            "12 s; queue: 1m30s",
            "12 s; queue: 2h15m",
            "12 s; queue: ≤ 1 s",
            "12 s; queue: 1e3 ms",
            "12 s (queue time was 2.0 s)",
            "12 s; queue time (median): 2.0 s",
        ):
            with self.subTest(good_queue=good_queue):
                new_row = f"| Wall-clock time (include queue time) | {good_queue} | 1.0 s | <= 1.0 s | Synthetic timing |"
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_row, new_row),
                )
                self.assertValid()

    def test_cross_platform_link_edge_cases_and_symlink_loop_link(self):
        self.use_report()
        for bad_target in (
            "experiments/%2e/case-1.md",
            "%2e/experiments/case-1.md",
            "./experiments/./case-1.md",
            "%43:experiments/case-1.md",
            "experiments/case-1.md:$DATA",
        ):
            with self.subTest(bad_target=bad_target):
                self.index.write_text(index_text(index_row("case-1", target=bad_target)), encoding="utf-8")
                self.assertEqual(["INVALID_REPORT_LINK"], [issue.code for issue in self.validate()])

        # Exact-case link check catches case mismatches regardless of host filesystem case sensitivity.
        report, _ = parse_report(self.experiments / "case-1.md", display_path="experiments/case-1.md")
        wrong_case_entry = IndexEntry("case-1", "Project", "Q", "ideal simulator", "planned", "experiments/CASE-1.md", 5)
        self.assertEqual(
            ["INDEX_LINK_MISMATCH"],
            [issue.code for issue in validate_index(self.index, [wrong_case_entry], [report], self.root)],
        )

        # Index link pointing to a symlink loop returns UNSAFE_REPORT_PATH, not REPORT_PATH_ESCAPE.
        loop = self.experiments / "loop.md"
        try:
            loop.symlink_to("loop.md")
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        self.index.write_text(index_text(index_row("case-1", target="experiments/loop.md")), encoding="utf-8")
        codes = self.codes()
        self.assertIn("UNSAFE_REPORT_PATH", codes)
        self.assertNotIn("REPORT_PATH_ESCAPE", codes)

    def test_simulator_placeholders_blank_other_metric_positional_qpu_and_invalid_verdict(self):
        # Ideal/noisy simulators reject non-N/A placeholder tokens on executed runs.
        for execution in ("ideal simulator", "noisy simulator"):
            for bad_val in ("TBD", "TODO", "<provider>", "—", "-", "unknown"):
                with self.subTest(execution=execution, bad_val=bad_val):
                    text = report_text(verdict="helpful-in-project", execution=execution).replace(
                        "- **Provider, device, and device/calibration date:** N/A",
                        f"- **Provider, device, and device/calibration date:** {bad_val}",
                    )
                    self.use_report(verdict="helpful-in-project", execution=execution, text=text)
                    self.assertEqual(["MISSING_FIELD"], [issue.code for issue in self.validate()])

        # Untouched blank 'Other project-specific measure' row fails with TEMPLATE_PLACEHOLDER; omitting it passes.
        blank_other = report_text(verdict="helpful-in-project").replace(
            "| Other project-specific measure | measured | baseline | threshold | Synthetic note |",
            "| Other project-specific measure | | | | |",
        )
        self.use_report(verdict="helpful-in-project", text=blank_other)
        self.assertEqual(["TEMPLATE_PLACEHOLDER"], [issue.code for issue in self.validate()])

        omitted_other = "\n".join(
            line for line in report_text(verdict="helpful-in-project").splitlines()
            if not line.startswith("| Other project-specific measure")
        ) + "\n"
        self.use_report(verdict="helpful-in-project", text=omitted_other)
        self.assertValid()

        # Positional QPU values containing ': ' or trailing 4th metadata still parse cleanly.
        labelled = "Provider: Example; device: Device 1; calibration date: 2026-11-14"
        for pos_qpu in (
            "IBM Quantum; Heron r2: 156q; 2026-11-14",
            "IBM Quantum; ibm_torino; 2026-11-14; backend version: 1.0.2",
        ):
            with self.subTest(pos_qpu=pos_qpu):
                text = report_text(verdict="helpful-in-project", execution="physical QPU").replace(labelled, pos_qpu)
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=text)
                self.assertValid()

        # Invalid or blank Verdict must not emit misleading "while planned" diagnostics.
        bad_verdict = (
            report_text(verdict="planned")
            .replace("- **Verdict:** planned", "- **Verdict:** completed")
            .replace("- **Project decision:** continue research", "- **Project decision:** N/A")
        )
        self.use_report(verdict="planned", text=bad_verdict)
        issues = self.validate()
        self.assertIn("INVALID_VERDICT", {issue.code for issue in issues})
        self.assertFalse(any("while planned" in issue.message for issue in issues))

    def test_commonmark_6space_fence_4space_pipe_bom_back_to_back_headers_and_exports(self):
        # 6-space indented code block inside a multiline field must NOT open an unclosed fence.
        six_space = report_text().replace(
            "- **Why quantum is a candidate:** Synthetic rationale for the candidate approach.",
            "- **Why quantum is a candidate:** Synthetic rationale.\n\n      ```markdown\n      example",
        )
        self.use_report(text=six_space)
        self.assertValid()

        # 4-space indented pipe lines are CommonMark indented code blocks, not malformed tables.
        four_space_report = report_text().replace(
            "| Metric | Quantum result |",
            "    | Indented | Code | Row |\n\n| Metric | Quantum result |",
        )
        self.write_report("case-1", four_space_report)
        self.index.write_text(index_text(index_row("case-1")) + "\n    | Foo | Bar |\n", encoding="utf-8")
        self.assertValid()

        # UTF-8 BOM on line 1 parses cleanly in both report and index.
        self.write_report("case-1", "\ufeff" + report_text().removeprefix("# Synthetic test report\n\n"))
        self.index.write_text("\ufeff" + index_text(index_row("case-1")).removeprefix("# Experiment index\n\n"), encoding="utf-8")
        self.assertValid()

        # Back-to-back identical headers emit missing-separator INVALID_*_ROW alongside DUPLICATE_*.
        hdr = "| Metric | Quantum result | Classical baseline | Useful threshold | Notes / uncertainty |"
        back_to_back = report_text().replace(hdr, f"{hdr}\n{hdr}")
        self.use_report(text=back_to_back)
        codes = self.codes()
        self.assertIn("DUPLICATE_METRIC_TABLE", codes)
        self.assertIn("INVALID_METRIC_ROW", codes)

        # Public API __all__ and blank scalar / Results fields.
        self.assertTrue(hasattr(ve, "__all__"))
        for sym in ve.__all__:
            self.assertTrue(hasattr(ve, sym), f"missing exported symbol {sym}")

        for blank_line in (
            "- **Verdict:**",
            "- **Execution type:**",
            "- **Date (UTC):**",
            "- **ID:**",
            "- **Execution outcome:**",
            "- **Artifacts:**",
        ):
            with self.subTest(blank_line=blank_line):
                prefix = blank_line
                lines = [prefix if line.startswith(prefix) else line for line in report_text().splitlines()]
                self.use_report(text="\n".join(lines) + "\n")
                self.assertIn("MISSING_FIELD", self.codes())

    def test_diagnostics_are_sorted_by_structured_key_deterministic_and_read_only(self):
        # Create issues on single-digit AND double-digit line numbers in the same file
        # to verify numeric line ordering (line 6 before line 11, not lexicographic '11' < '6').
        text = (
            report_text()
            .replace("- **Date (UTC):** 2026-11-15", "- **Date (UTC):** bad-date")
            .replace("- **Verdict:** planned", "- **Verdict:** bad")
        )
        self.use_report(text=text)
        self.index.write_text(index_text(index_row("orphan"), PLACEHOLDER), encoding="utf-8")
        before = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        first = self.validate()
        second = self.validate()
        after = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(first, second)
        expected_order = sorted(first, key=lambda item: (item.path, item.line, item.code, item.message))
        self.assertEqual(expected_order, first)
        report_issues = [item for item in first if item.path == "experiments/case-1.md"]
        self.assertGreaterEqual(len(report_issues), 2)
        self.assertLess(report_issues[0].line, 10)
        self.assertGreaterEqual(report_issues[-1].line, 10)
        self.assertEqual(before, after)
        self.assertTrue(all(str(line).startswith(("EXPERIMENTS.md:", "experiments/")) for line in first))

    def test_direct_parse_and_validate_helpers_preserve_display_paths(self):
        report_path = self.write_report("case-1", report_text("case-1"))
        report, parsed_issues = parse_report(report_path, display_path="experiments/case-1.md")
        self.assertEqual([], parsed_issues)
        self.assertEqual([], validate_report(report, display_path="experiments/case-1.md"))
        entries, idx_issues = parse_index(self.index, display_path="EXPERIMENTS.md")
        self.assertEqual([], idx_issues)
        self.assertEqual(1, len(entries))

    def test_malformed_table_and_index_rows(self):
        text = report_text().replace(
            "| Task quality / validity | unknown | valid | >= valid | Synthetic evidence |",
            "| Task quality / validity | unknown |",
        )
        self.use_report(text=text)
        self.assertIn("INVALID_METRIC_ROW", self.codes())
        self.index.write_text(index_text("| too | few |"), encoding="utf-8")
        self.assertIn("INVALID_INDEX_ROW", self.codes())

    def test_end_to_end_atx_heading_stripping_is_linear_time(self):
        # Verify linear-time ATX trailing-hash stripping inside parse_report() without ReDoS.
        for label, heading in (
            ("spaces_non_hash", "## a" + " " * 50000 + "x"),
            ("spaces_hashes_non_hash", "## a" + " " * 30000 + "#" * 30000 + "x"),
            ("spaces_hashes_trailing", "## a" + " " * 30000 + "#" * 30000 + " " * 10000),
        ):
            with self.subTest(case=label):
                report_path = self.write_report("case-1", report_text() + f"\n{heading}\n")
                t0 = time.process_time()
                report, issues = parse_report(report_path, display_path="experiments/case-1.md")
                elapsed = time.process_time() - t0
                self.assertEqual([], issues)
                self.assertLess(elapsed, 3.0, f"parse_report took {elapsed:.3f}s on {label}")
                if label == "spaces_hashes_trailing":
                    self.assertIn("a", report.sections)

        # Verify normal ATX closing-hash semantics: strip spaced trailing hashes, preserve C#, skip empty/hash-only.
        atx_text = (
            report_text()
            .replace("## Record", "## Record ##  ")
            .replace("## Results", "## Results\t###")
            + "\n## C#\n\n## ###\n"
        )
        report_path = self.write_report("case-1", atx_text)
        report, issues = parse_report(report_path, display_path="experiments/case-1.md")
        self.assertEqual([], issues)
        self.assertIn("Record", report.sections)
        self.assertIn("Results", report.sections)
        self.assertIn("C#", report.sections)
        self.assertNotIn("###", report.sections)

        # Also check linear time on updated shots/queue regexes with large non-matching inputs.
        for label, fn in (
            ("shots_per", lambda: ve._SHOTS_AFTER_PLURAL_PATTERN.search("shots per " + "a " * 25000 + "x")),
            ("shots_before", lambda: ve._SHOTS_BEFORE_PATTERN.search("1 " + " " * 50000 + "x")),
            ("queue_before", lambda: ve._QUEUE_BEFORE_PATTERN.search("1 s queue" + " " * 50000 + "x")),
        ):
            with self.subTest(pattern=label):
                t0 = time.process_time()
                fn()
                elapsed = time.process_time() - t0
                self.assertLess(elapsed, 2.0, f"{label} pattern took {elapsed:.3f}s")

    def test_unsearchable_dirs_and_failed_report_reads_emit_read_error_without_cascades(self):
        # Invalid UTF-8 targeted report suppresses ORPHAN_INDEX_ROW for that row while keeping real orphans.
        (self.experiments / "bad-utf8.md").write_bytes(b"\xff\xfe\x00invalid utf-8")
        self.index.write_text(
            index_text(index_row("bad-utf8")),
            encoding="utf-8",
        )
        self.assertEqual(["READ_ERROR"], [issue.code for issue in self.validate()])

        # Leading ./ in the index link still suppresses cascading ORPHAN_INDEX_ROW.
        self.index.write_text(
            index_text(index_row("bad-utf8", target="./experiments/bad-utf8.md")),
            encoding="utf-8",
        )
        self.assertEqual(["READ_ERROR"], [issue.code for issue in self.validate()])

        # Unrelated genuinely missing index row still emits ORPHAN_INDEX_ROW alongside READ_ERROR.
        self.index.write_text(
            index_text(index_row("bad-utf8"), index_row("truly-missing")),
            encoding="utf-8",
        )
        issues = self.validate()
        self.assertEqual({"READ_ERROR", "ORPHAN_INDEX_ROW"}, {issue.code for issue in issues})
        orphan_issues = [issue for issue in issues if issue.code == "ORPHAN_INDEX_ROW"]
        self.assertEqual(1, len(orphan_issues))
        self.assertIn("truly-missing", orphan_issues[0].message)
        (self.experiments / "bad-utf8.md").unlink()

        if hasattr(os, "geteuid") and os.geteuid() != 0:
            # Unreadable regular report file (chmod 0000) suppresses ORPHAN_INDEX_ROW / UNSAFE_REPORT_PATH.
            locked_report = self.write_report("locked")
            self.index.write_text(index_text(index_row("locked")), encoding="utf-8")
            os.chmod(locked_report, 0o000)
            try:
                issues = self.validate()
                self.assertEqual(["READ_ERROR"], [issue.code for issue in issues])
                self.assertEqual(["experiments/locked.md"], [issue.path for issue in issues])
            finally:
                os.chmod(locked_report, 0o600)
            locked_report.unlink()

            # Unsearchable experiments/ (chmod 0400 and 0000, plus 0100) emits READ_ERROR without crash or cascades.
            self.use_report("case-1")
            for mode in (0o400, 0o000, 0o100):
                with self.subTest(target="experiments", mode=oct(mode)):
                    os.chmod(self.experiments, mode)
                    try:
                        issues = self.validate()
                        self.assertEqual(["READ_ERROR"], [issue.code for issue in issues])
                        self.assertEqual(["experiments"], [issue.path for issue in issues])
                    finally:
                        os.chmod(self.experiments, 0o700)

            # Direct validate_index() with unsearchable experiments/ (chmod 0400) emits READ_ERROR, not crash/ORPHAN/UNSAFE.
            entry = IndexEntry("case-1", "Project", "Q", "ideal simulator", "planned", "experiments/case-1.md", 5)
            os.chmod(self.experiments, 0o400)
            try:
                issues = validate_index(self.index, [entry], [], self.root)
                self.assertEqual(["READ_ERROR"], [issue.code for issue in issues])
            finally:
                os.chmod(self.experiments, 0o700)

            # Unsearchable root (chmod 0400 and 0000) emits structured READ_ERROR without uncaught PermissionError.
            for mode in (0o400, 0o000):
                with self.subTest(target="root", mode=oct(mode)):
                    os.chmod(self.root, mode)
                    try:
                        repo_issues = self.validate()
                        self.assertEqual(["READ_ERROR"], [issue.code for issue in repo_issues])
                        self.assertEqual(["."], [issue.path for issue in repo_issues])
                        idx_issues = validate_index(self.index, [entry], [], self.root)
                        self.assertEqual(["READ_ERROR"], [issue.code for issue in idx_issues])
                    finally:
                        os.chmod(self.root, 0o700)

            # Unsearchable parent of root (chmod 0400) emits structured READ_ERROR rather than INVALID_ROOT.
            locked_parent = self.base / "locked-parent"
            child_root = locked_parent / "repo"
            child_root.mkdir(parents=True)
            os.chmod(locked_parent, 0o400)
            try:
                parent_issues = validate_repository(child_root)
                self.assertEqual(["READ_ERROR"], [issue.code for issue in parent_issues])
                self.assertEqual(["."], [issue.path for issue in parent_issues])
            finally:
                os.chmod(locked_parent, 0o700)

    def test_gpu_hardware_mixed_strings_trailing_semicolons_and_contradictory_labels(self):
        base = report_text(verdict="planned", execution="classical GPU simulation")
        old = "- **Provider, device, and device/calibration date:** Local workstation; NVIDIA RTX 4090 (24 GB); N/A"

        for good_hw in (
            "Google Colab; NVIDIA A100-SXM4-80GB; calibration date: N/A",
            "Google Colab; A100-SXM4-80GB; date: 2026-12-26",
            "Provider: Google Colab; A100-SXM4-80GB; N/A",
            "Provider: Google Colab; NVIDIA A100-SXM4-80GB; calibration date: N/A",
            "NVIDIA RTX 4090;",
            "NVIDIA RTX 4090; ",
            "**NVIDIA RTX 4090;**",
            "Provider: Local; GPU: NVIDIA RTX 4090; calibration date: N/A;",
        ):
            with self.subTest(good_hw=good_hw):
                self.use_report(
                    verdict="planned",
                    execution="classical GPU simulation",
                    text=base.replace(old, f"- **Provider, device, and device/calibration date:** {good_hw}"),
                )
                self.assertValid()

        for bad_hw in (
            "device: N/A; GPU: NVIDIA A100-SXM4-80GB",
            "hardware: N/A; GPU: NVIDIA A100-SXM4-80GB",
            "**device: N/A**; GPU: NVIDIA A100-SXM4-80GB",
            "*hardware: N/A*; GPU: NVIDIA A100-SXM4-80GB",
            "Provider: Local; **device: N/A**",
            "Local workstation; **hardware: N/A**; calibration date: N/A",
            "GPU: A100; GPU: H100; device: A100",
            "Local workstation; N/A; calibration date: N/A",
            "Provider: Google Colab; N/A; calibration date: N/A",
            "Provider: AWS; calibration date: N/A",
            "NVIDIA RTX 4090;;",
        ):
            with self.subTest(bad_hw=bad_hw):
                self.use_report(
                    verdict="planned",
                    execution="classical GPU simulation",
                    text=base.replace(old, f"- **Provider, device, and device/calibration date:** {bad_hw}"),
                )
                issues = self.validate()
                self.assertEqual(["GPU_HARDWARE_REQUIRED"], [issue.code for issue in issues])
                self.assertIn("e.g.", issues[0].message)

    def test_exact_report_relpath_cwd_relative_symlink_and_aliased_roots(self):
        self.use_report("case-1")
        entry = IndexEntry("case-1", "Project", "Q", "ideal simulator", "planned", "experiments/case-1.md", 5)
        wrong_case = IndexEntry("case-1", "Project", "Q", "ideal simulator", "planned", "experiments/CASE-1.md", 5)

        # CWD-relative validate_index() calls from parent directory and experiments/ directory.
        old_cwd = os.getcwd()
        try:
            os.chdir(self.base)
            rel_report, issues = parse_report(Path("repo/experiments/case-1.md"))
            self.assertEqual([], issues)
            self.assertEqual([], validate_index(Path("repo/EXPERIMENTS.md"), [entry], [rel_report], Path("repo")))
            self.assertEqual(
                ["INDEX_LINK_MISMATCH"],
                [item.code for item in validate_index(Path("repo/EXPERIMENTS.md"), [wrong_case], [rel_report], Path("repo"))],
            )

            os.chdir(self.experiments)
            inner_report, issues = parse_report(Path("case-1.md"))
            self.assertEqual([], issues)
            self.assertEqual([], validate_index(Path("../EXPERIMENTS.md"), [entry], [inner_report], Path("..")))
            self.assertEqual(
                ["INDEX_LINK_MISMATCH"],
                [item.code for item in validate_index(Path("../EXPERIMENTS.md"), [wrong_case], [inner_report], Path(".."))],
            )
        finally:
            os.chdir(old_cwd)

        # Simulated Windows 8.3-aliased root + case-insensitive resolve() where
        # experiments/CASE-1.md resolves to the same real path as experiments/case-1.md.
        aliased_root = self.base / "REPO~1"
        aliased_report_path = aliased_root / "experiments" / "case-1.md"
        real_root = self.root.resolve(strict=True)
        real_report_path = (self.experiments / "case-1.md").resolve(strict=True)
        case_mismatch_path = real_root / "experiments" / "CASE-1.md"
        orig_resolve = Path.resolve

        def fake_resolve(path_obj, strict=False):
            if path_obj == aliased_root:
                return real_root
            if path_obj in (aliased_report_path, case_mismatch_path):
                return real_report_path
            return orig_resolve(path_obj, strict=strict)

        with mock.patch.object(Path, "resolve", fake_resolve):
            aliased_report = ExperimentReport(
                aliased_report_path,
                {
                    "ID": FieldValue("case-1", 5),
                    "Project": FieldValue("Project", 7),
                    "Execution type": FieldValue("ideal simulator", 22),
                    "Verdict": FieldValue("planned", 11),
                },
                {"Record": 3},
                (),
            )
            self.assertEqual([], validate_index(self.index, [entry], [aliased_report], aliased_root))
            self.assertEqual(
                ["INDEX_LINK_MISMATCH"],
                [item.code for item in validate_index(self.index, [wrong_case], [aliased_report], aliased_root)],
            )

        # Symlinked root preserves exact-case checking.
        symlink_root = self.base / "link-repo"
        try:
            symlink_root.symlink_to(self.root, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        sym_report, issues = parse_report(symlink_root / "experiments" / "case-1.md", display_path="experiments/case-1.md")
        self.assertEqual([], issues)
        self.assertEqual([], validate_index(symlink_root / "EXPERIMENTS.md", [entry], [sym_report], symlink_root))
        self.assertEqual(
            ["INDEX_LINK_MISMATCH"],
            [item.code for item in validate_index(symlink_root / "EXPERIMENTS.md", [wrong_case], [sym_report], symlink_root)],
        )

    def test_indented_fenced_code_blocks_after_nested_subbullets_preserve_fields_and_headings(self):
        text = report_text(verdict="helpful-in-project").replace(
            "- **Reproduction command / notebook:** python synthetic_example.py",
            (
                "- **Reproduction command / notebook:**\n"
                "  - Step 1: setup\n"
                "    - Step 1a: nested detail\n"
                "      ```sh\n"
                "      ## Record\n"
                "      - **ID:** fake-nested\n"
                "      python3 prep.py\n"
                "      ```\n"
                "    ```sh\n"
                "    ## Results\n"
                "    python3 run.py\n"
                "    ```\n"
                "  ```sh\n"
                "  ## Decision\n"
                "  python3 verify.py\n"
                "  ```\n"
                "  - Step 2: trailing bullet after fences"
            ),
        ).replace(
            "- **Artifacts:** Synthetic local artifacts recorded.",
            (
                "- **Artifacts:**\n"
                "  1. Notebook:\n"
                "     ```markdown\n"
                "         ```\n"
                "     ## Results\n"
                "     ```\n"
                "  2. Raw log: `experiments/case-1/out.json`"
            ),
        )
        self.use_report(verdict="helpful-in-project", text=text)
        self.assertValid()

        parsed, parse_issues = parse_report(self.experiments / "case-1.md", display_path="experiments/case-1.md")
        self.assertEqual([], parse_issues)
        repro = parsed.fields["Reproduction command / notebook"].value
        self.assertIn("python3 prep.py", repro)
        self.assertIn("python3 run.py", repro)
        self.assertIn("python3 verify.py", repro)
        self.assertIn("Step 2: trailing bullet after fences", repro)
        artifacts = parsed.fields["Artifacts"].value
        self.assertIn("experiments/case-1/out.json", artifacts)

        # Empty list markers (e.g. `10.` or nested `-`) still push CommonMark container indentation
        # so indented fenced code blocks under them open cleanly and do not leak headings.
        empty_sub_text = report_text(verdict="helpful-in-project").replace(
            "- **Reproduction command / notebook:** python synthetic_example.py",
            (
                "- **Reproduction command / notebook:**\n"
                "  10.\n"
                "      ```sh\n"
                "## Results\n"
                "      python3 empty_ordered.py\n"
                "      ```\n"
                "  -\n"
                "    -\n"
                "      ```sh\n"
                "## Decision\n"
                "      python3 empty_nested.py\n"
                "      ```"
            ),
        )
        self.use_report(verdict="helpful-in-project", text=empty_sub_text)
        self.assertValid()
        parsed_empty, empty_issues = parse_report(self.experiments / "case-1.md", display_path="experiments/case-1.md")
        self.assertEqual([], empty_issues)
        empty_repro = parsed_empty.fields["Reproduction command / notebook"].value
        self.assertIn("python3 empty_ordered.py", empty_repro)
        self.assertIn("python3 empty_nested.py", empty_repro)
        self.assertNotIn("```sh", empty_repro)

        # Column-0 code fences close an active multiline field rather than being absorbed into it.
        col0_fence = report_text(verdict="helpful-in-project").replace(
            "- **Reproduction command / notebook:** python synthetic_example.py",
            "- **Reproduction command / notebook:**\n```sh\npython3 unindented.py\n```",
        )
        self.use_report(verdict="helpful-in-project", text=col0_fence)
        self.assertEqual(["MISSING_FIELD"], [item.code for item in self.validate()])
        parsed_col0, col0_issues = parse_report(self.experiments / "case-1.md", display_path="experiments/case-1.md")
        self.assertEqual([], col0_issues)
        self.assertEqual("", parsed_col0.fields["Reproduction command / notebook"].value)

    def test_qpu_metadata_positional_colon_bad_date_trailing_date_and_unknown_bypass(self):
        labelled = "Provider: Example; device: Device 1; calibration date: 2026-11-14"

        # Planned 2-component colon device name stays positional and valid.
        planned_colon = report_text(verdict="planned", execution="physical QPU").replace(
            labelled,
            "IBM Quantum; Heron r2: 156q",
        )
        self.use_report(verdict="planned", execution="physical QPU", text=planned_colon)
        self.assertValid()

        # Executed 2-component colon device name emits ONLY QPU_DATE_REQUIRED (no provider/device cascade).
        exec_colon = report_text(verdict="helpful-in-project", execution="physical QPU").replace(
            labelled,
            "IBM Quantum; Heron r2: 156q",
        )
        self.use_report(verdict="helpful-in-project", execution="physical QPU", text=exec_colon)
        self.assertEqual(["QPU_DATE_REQUIRED"], [issue.code for issue in self.validate()])

        # Bad-date 3-component strings stay positional without cascading provider/device errors.
        for bad_date_val in (
            "IBM Quantum; Heron r2: 156q; 2026-02-30",
            "IBM Quantum; ibm_torino; 2026-02-30; backend version: 1.0.2",
            "IBM Quantum; Heron r2: 156q; TBD",
            "IBM Quantum; ibm_torino; calibration date: 2026-02-30",
            "IBM Quantum; ibm_torino; calibration date: 2026-11-14; calibration date: 2026-11-15",
        ):
            for verdict in ("planned", "helpful-in-project"):
                with self.subTest(bad_date_val=bad_date_val, verdict=verdict):
                    text = report_text(verdict=verdict, execution="physical QPU").replace(labelled, bad_date_val)
                    self.use_report(verdict=verdict, execution="physical QPU", text=text)
                    self.assertEqual(["QPU_DATE_REQUIRED"], [issue.code for issue in self.validate()])

        # Trailing recognized date labels do not wipe positional provider/device.
        for trailing_valid in (
            "IBM Quantum; ibm_torino; calibration date: 2026-11-14",
            "IBM Quantum; Heron r2: 156q; calibration date: 2026-11-14",
            "IBM Quantum; ibm_torino; date: 2026-11-14",
            "IBM Quantum; ibm_torino; calibration date: 2026-11-14; run date: 2026-11-15",
            "IBM Quantum; ibm_torino; 2026-11-14; run date: 2026-11-15",
        ):
            with self.subTest(trailing_valid=trailing_valid):
                text = report_text(verdict="helpful-in-project", execution="physical QPU").replace(labelled, trailing_valid)
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=text)
                self.assertValid()

        planned_trailing_unknown = report_text(verdict="planned", execution="physical QPU").replace(
            labelled,
            "IBM Quantum; ibm_torino; calibration date: unknown",
        )
        self.use_report(verdict="planned", execution="physical QPU", text=planned_trailing_unknown)
        self.assertValid()

        # Placeholder behind an unrecognized colon label in the device slot cannot bypass device validation.
        for bypass_val in (
            "IBM Quantum; hardware: unknown; 2026-11-14",
            "IBM Quantum; hardware: N/A; 2026-11-14",
            "IBM Quantum; backend: TBD; 2026-11-14",
            "IBM Quantum; hardware: `unknown`; 2026-11-14",
            "IBM Quantum; **hardware: unknown**; 2026-11-14",
            "IBM Quantum; *hardware: unknown*; 2026-11-14",
            "IBM Quantum; hardware:unknown; 2026-11-14",
        ):
            with self.subTest(bypass_val=bypass_val):
                text = report_text(verdict="helpful-in-project", execution="physical QPU").replace(labelled, bypass_val)
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=text)
                self.assertEqual(["QPU_DEVICE_REQUIRED"], [issue.code for issue in self.validate()])

        # Whole-component bold/italic wrappers around labeled placeholders cannot bypass QPU validation either.
        for wrapped_val, expected_codes in (
            ("**Provider: unknown**; **device: N/A**; **calibration date: 2026-11-14**", {"QPU_PROVIDER_REQUIRED", "QPU_DEVICE_REQUIRED"}),
            ("**Provider: unknown**; **device: N/A**; 2026-11-14", {"QPU_PROVIDER_REQUIRED", "QPU_DEVICE_REQUIRED", "QPU_DATE_REQUIRED"}),
        ):
            with self.subTest(wrapped_val=wrapped_val):
                bold_wrapped = report_text(verdict="helpful-in-project", execution="physical QPU").replace(
                    labelled,
                    wrapped_val,
                )
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=bold_wrapped)
                self.assertEqual(expected_codes, self.codes())

    def test_qpu_shots_reads_and_queue_time_edge_cases(self):
        base = report_text(verdict="helpful-in-project", execution="physical QPU")
        old_circuit = "- **Circuit details:** Depth 4; two-qubit gates; shots: 1024"

        for bad_circuit in (
            "Depth 4; 2 read errors",
            "Depth 4; 2 read-only ancillas",
            "Depth 4; 2-read-only ancillas",
            "Depth 4; stage 1 read latency 500 ns",
        ):
            with self.subTest(bad_circuit=bad_circuit):
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_circuit, f"- **Circuit details:** {bad_circuit}"),
                )
                self.assertEqual(["QPU_SHOTS_REQUIRED"], [issue.code for issue in self.validate()])

        for good_circuit in (
            "Depth 4; shots per Pauli term: 4096",
            "Depth 4; reads per QUBO instance: 1000",
        ):
            with self.subTest(good_circuit=good_circuit):
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_circuit, f"- **Circuit details:** {good_circuit}"),
                )
                self.assertValid()

        old_row = "| Wall-clock time (include queue time) | 1.0 s; queue: 2.0 s | 1.0 s | <= 1.0 s | Synthetic timing |"
        for bad_queue in (
            "1.0 s; queue: 12:30 UTC",
            "1.0 s; queue: 12:30 PM",
            "1.0 s; queue: 12:30 AM",
            "1.0 s; queue: 12:30:00 UTC",
            "1.0 s; queue: 12:30 PT",
            "1.0 s; queue: 12:30 ET",
            "1.0 s; queue: 12:30 - 12:35 UTC",
            "1.0 s; queue: 12:30–12:35 PM",
            "12:30 UTC in queue",
            "12:30 PM queue",
            "10 s queue: 12:30 UTC",
            "10 s queue: 12:30 PM",
            "10 s queue time median: unknown",
            "10 s queue time (median): unknown",
            "10 s queue time (median): N/A",
            "10 s queue time median: 12:30 UTC",
            "10 s queue time (median): 12:30 PM",
        ):
            with self.subTest(bad_queue=bad_queue):
                new_row = f"| Wall-clock time (include queue time) | {bad_queue} | 1.0 s | <= 1.0 s | Synthetic timing |"
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_row, new_row),
                )
                self.assertEqual(["QPU_QUEUE_REQUIRED"], [issue.code for issue in self.validate()])

        for good_queue in (
            "1.0 s; queue: 1e-3 s",
            "1.0 s; queue: 2.5e-2 s",
            "1.0 s; queue time of 2.0 s",
            "1.0 s; queue time median: 2.0 s",
            "2 s queue time: see log",
            "2 s queue time (not billed)",
            "2 s in queue (unknown reason)",
            "1.0 s; queue: 02:15 (est.)",
        ):
            with self.subTest(good_queue=good_queue):
                new_row = f"| Wall-clock time (include queue time) | {good_queue} | 1.0 s | <= 1.0 s | Synthetic timing |"
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_row, new_row),
                )
                self.assertValid()

    def test_duplicate_placeholder_and_placeholder_other_metric_row_and_case_sensitivity(self):
        # Duplicate empty-ledger placeholders emit DUPLICATE_INDEX_ROW, never MISSING_PLACEHOLDER.
        self.index.write_text(index_text(PLACEHOLDER, PLACEHOLDER), encoding="utf-8")
        self.assertEqual(["DUPLICATE_INDEX_ROW"], [issue.code for issue in self.validate()])

        # Direct validate_index() also emits DUPLICATE_INDEX_ROW for duplicates and MISSING_PLACEHOLDER for zero.
        p1 = IndexEntry("—", "—", "No experiment runs recorded", "—", "—", "—", 5)
        p2 = IndexEntry("—", "—", "No experiment runs recorded", "—", "—", "—", 6)
        self.assertEqual(
            ["DUPLICATE_INDEX_ROW"],
            [issue.code for issue in validate_index(self.index, [p1, p2], [], self.root)],
        )
        self.assertEqual(
            ["MISSING_PLACEHOLDER"],
            [issue.code for issue in validate_index(self.index, [], [], self.root)],
        )

        # Other project-specific measure with all four cells as placeholder tokens fails TEMPLATE_PLACEHOLDER.
        old_other = "| Other project-specific measure | measured | baseline | threshold | Synthetic note |"
        for placeholder_row in (
            "| Other project-specific measure | — | — | — | — |",
            "| Other project-specific measure | N/A | N/A | N/A | N/A |",
            "| Other project-specific measure | TBD | TBD | TBD | TBD |",
            "| Other project-specific measure | - | - | - | - |",
            "| Other project-specific measure | unknown | N/A | TBD | — |",
        ):
            with self.subTest(placeholder_row=placeholder_row):
                text = report_text(verdict="helpful-in-project").replace(old_other, placeholder_row)
                self.use_report(verdict="helpful-in-project", text=text)
                self.assertEqual(["TEMPLATE_PLACEHOLDER"], [issue.code for issue in self.validate()])

        # At least one concrete cell in Other project-specific measure passes.
        partial_other = report_text(verdict="planned").replace(
            "| Other project-specific measure | unknown | baseline | threshold | Synthetic note |",
            "| Other project-specific measure | unknown | unknown | <= 2% gap | N/A |",
        )
        self.use_report(verdict="planned", text=partial_other)
        self.assertValid()

        # Planned ideal/noisy simulator permits unknown hardware, while executed rejects it.
        for execution in ("ideal simulator", "noisy simulator"):
            with self.subTest(execution=execution, verdict="planned"):
                text = report_text(verdict="planned", execution=execution).replace(
                    "- **Provider, device, and device/calibration date:** N/A",
                    "- **Provider, device, and device/calibration date:** unknown",
                )
                self.use_report(verdict="planned", execution=execution, text=text)
                self.assertValid()

        # Verdict and Execution type are exact-case (while Project decision is case-insensitive).
        self.use_report(text=report_text().replace("- **Verdict:** planned", "- **Verdict:** Planned"))
        self.assertIn("INVALID_VERDICT", self.codes())
        self.use_report(text=report_text().replace("- **Execution type:** ideal simulator", "- **Execution type:** Ideal Simulator"))
        self.assertIn("INVALID_EXECUTION", self.codes())

    def test_crlf_files_and_end_to_end_classical_gpu_simulation_fixture(self):
        # CRLF line endings in both report and index validate cleanly.
        crlf_report = (
            report_text(verdict="helpful-in-project")
            .replace(
                "- **Reproduction command / notebook:** python synthetic_example.py",
                "- **Reproduction command / notebook:**\n  - Run:\n    ```sh\n    python3 synthetic_example.py\n    ```",
            )
            .replace("\n", "\r\n")
        )
        crlf_index = index_text(index_row("case-1", verdict="helpful-in-project")).replace("\n", "\r\n")
        (self.experiments / "case-1.md").write_bytes(crlf_report.encode("utf-8"))
        self.index.write_bytes(crlf_index.encode("utf-8"))
        self.assertValid()

        # End-to-end realistic classical GPU simulation fixture (noisy GPU run + per-experiment artifacts subdir).
        (self.experiments / "case-1.md").unlink()
        exp_id = "EXP-GPU-001"
        artifact_dir = self.experiments / exp_id
        artifact_dir.mkdir()
        (artifact_dir / "run_gpu_qaoa.py").write_text("print('synthetic')\n", encoding="utf-8")
        (artifact_dir / "notes.md").write_text("# Unvalidated artifact note\n", encoding="utf-8")
        (artifact_dir / "metrics.json").write_text('{"gap": 0.012}\n', encoding="utf-8")

        gpu_report = f"""# GPU-accelerated noisy QAOA benchmark

## Record

- **ID:** {exp_id}
- **Date (UTC):** 2026-12-26
- **Project:** robotics-qubo
- **Project revision / commit:** deadbeef1234
- **Owner or agent contributors:** Agent-assisted benchmark; synthetic fixture
- **Human review:** not reviewed
- **Verdict:** worked-no-advantage

## Project question and hypothesis

- **Project task:** Solve a 16-variable task-assignment QUBO for grasp sequencing.
- **Current classical method:** SciPy MILP / simulated annealing baseline on CPU.
- **Hypothesis:** Depth-2 QAOA under realistic depolarizing noise may match heuristic solution quality faster.
- **Success threshold:** Optimality gap <= 1% and wall-clock <= 0.5 s on 16-variable instances.
- **Why quantum is a candidate:** QAOA targets structured combinatorial QUBO formulations directly.

## Method and execution

- **Algorithm / model:** QAOA (p=2) with COBYLA outer optimizer
- **Execution type:** classical GPU simulation
- **Framework and version:** cuQuantum / PennyLane Lightning GPU 0.39.0
- **Provider, device, and device/calibration date:** Google Colab; NVIDIA A100-SXM4-80GB; calibration date: N/A
- **Problem size:** 16 qubits, 16 binary variables, 48 quadratic couplings
- **Circuit details:** Depth 18, 96 two-qubit gates, 4096 shots; depolarizing noise model (1q p=0.001, 2q p=0.01) simulated on GPU.
- **Input and evaluation data:** Synthetic 20-instance benchmark suite (seed 20261226, SHA-256 recorded in artifacts).
- **Reproduction command / notebook:**
  - Run from repository root:
    ```sh
    python3 experiments/{exp_id}/run_gpu_qaoa.py --seed 20261226
    ```

## Baseline and measurements

| Metric | Quantum result | Classical baseline | Useful threshold | Notes / uncertainty |
| --- | --- | --- | --- | --- |
| Task quality / validity | 1.2% mean optimality gap | 0.0% exact MILP gap | <= 1.0% gap | 20 synthetic instances |
| Wall-clock time (include queue time) | 4.8 s (GPU sim; no QPU queue) | 0.04 s (8-core CPU) | <= 0.5 s | Excludes Colab cold start |
| Compute or provider cost | 0.12 USD (Colab compute units) | 0.00 USD (local CPU) | <= 0.05 USD | Estimated unit rate |
| Reliability / run-to-run variation | std 0.4% across 5 seeds | deterministic (0.0% std) | std <= 0.5% | Shot and noise variance |

## Results

- **Execution outcome:** Completed all 20 instances on Colab A100 with saved JSON logs.
- **Task-validity outcome:** All returned bitstrings satisfied task-assignment constraints.
- **Comparison outcome:** Did not meet the <= 1.0% gap or <= 0.5 s wall-clock thresholds against exact MILP.
- **Artifacts:**
  - Script: `experiments/{exp_id}/run_gpu_qaoa.py`
  - Raw metrics: `experiments/{exp_id}/metrics.json`
  - Notes: `experiments/{exp_id}/notes.md`
- **Limitations:** Classical GPU simulation with simplified depolarizing noise; small 16-variable problem regime.

## Decision

- **Project decision:** defer
- **Reason:** Classical MILP solved all 16-variable instances optimally 100x faster at zero marginal cost.
- **What would change the decision:** Larger structured instances where exact MILP exceeds 10 s and QAOA gap stays <= 1%.
- **Next step and owner:** Owner decides whether to test larger instances or close the line of inquiry.
"""
        self.write_report(exp_id, gpu_report)
        self.index.write_text(
            index_text(
                index_row(
                    exp_id,
                    project="robotics-qubo",
                    execution="classical GPU simulation",
                    verdict="worked-no-advantage",
                    question="Does noisy GPU-simulated QAOA beat classical MILP on 16-variable grasp QUBOs?",
                )
            ),
            encoding="utf-8",
        )
        self.assertValid()

    def test_pr2_review_regressions_shots_queue_qpu_diagnostics_and_escaping(self):
        base = report_text(verdict="helpful-in-project", execution="physical QPU")
        old_circuit = "- **Circuit details:** Depth 4; two-qubit gates; shots: 1024"
        for bad_circuit in (
            "Depth 4; shots per circuit unknown for 16 qubits",
            "Depth 4; shots/circuit not recorded on 12 qubits",
            "Depth 4; shots per circuit with 2-qubit gates",
            "Depth 4; 2 shot-noise terms",
        ):
            with self.subTest(bad_circuit=bad_circuit):
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_circuit, f"- **Circuit details:** {bad_circuit}"),
                )
                self.assertEqual(["QPU_SHOTS_REQUIRED"], [issue.code for issue in self.validate()])

        for good_circuit in (
            "QUBO; 1 read per instance",
            "Depth 4; shots per circuit 4096",
        ):
            with self.subTest(good_circuit=good_circuit):
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_circuit, f"- **Circuit details:** {good_circuit}"),
                )
                self.assertValid()

        old_row = "| Wall-clock time (include queue time) | 1.0 s; queue: 2.0 s | 1.0 s | <= 1.0 s | Synthetic timing |"
        for bad_queue in (
            "10 s queue time est.: unknown",
            "10 s queue time approx.: unknown",
            "10 s queue time est. unknown",
            "10 s queue time is 12:30 UTC",
            "10 s queue time was 12:30 PM",
            "10 s queue time 12:30 UTC",
            "10 s queue time est. 12:30 UTC",
            "10 s queue time of unknown",
            "10 s queue time of 12:30 UTC",
            "10 s queue time: ~12:30 UTC",
            "10 s queue time not recorded",
            "10 s queue time (not recorded)",
            "10 s queue: —",
            "10 s queue: <TBD>",
            "1.0 s; queue: 12:30 EST",
            "1.0 s; queue: 12:30Z",
            "1.0 s; queue: 12:30+02:00",
        ):
            with self.subTest(bad_queue=bad_queue):
                new_row = f"| Wall-clock time (include queue time) | {bad_queue} | 1.0 s | <= 1.0 s | Synthetic timing |"
                self.use_report(
                    verdict="helpful-in-project",
                    execution="physical QPU",
                    text=base.replace(old_row, new_row),
                )
                self.assertEqual(["QPU_QUEUE_REQUIRED"], [issue.code for issue in self.validate()])

        # Mutation-killing QPU metadata cases and actionable diagnostic messages.
        labelled = "Provider: Example; device: Device 1; calibration date: 2026-11-14"
        for verdict in ("planned", "helpful-in-project"):
            with self.subTest(case="comp1_recognized_date", verdict=verdict):
                text = report_text(verdict=verdict, execution="physical QPU").replace(
                    labelled, "IBM Quantum; calibration date: 2026-11-14"
                )
                self.use_report(verdict=verdict, execution="physical QPU", text=text)
                issues = self.validate()
                self.assertEqual({"QPU_PROVIDER_REQUIRED", "QPU_DEVICE_REQUIRED"}, {item.code for item in issues})
                self.assertTrue(all("e.g." in item.message for item in issues))

            with self.subTest(case="positional_bad_date_with_valid_run_date", verdict=verdict):
                text = report_text(verdict=verdict, execution="physical QPU").replace(
                    labelled, "IBM Quantum; ibm_torino; 2026-02-30; run date: 2026-11-15"
                )
                self.use_report(verdict=verdict, execution="physical QPU", text=text)
                issues = self.validate()
                self.assertEqual(["QPU_DATE_REQUIRED"], [item.code for item in issues])
                self.assertIn("e.g.", issues[0].message)

            with self.subTest(case="duplicate_qpu_date_label_message", verdict=verdict):
                text = report_text(verdict=verdict, execution="physical QPU").replace(
                    labelled,
                    "Provider: IBM; device: ibm_torino; calibration date: 2026-11-14; calibration date: 2026-11-15",
                )
                self.use_report(verdict=verdict, execution="physical QPU", text=text)
                issues = self.validate()
                self.assertEqual(["QPU_DATE_REQUIRED"], [item.code for item in issues])
                self.assertIn("duplicate", issues[0].message)

        valid_exec_unknown_run = report_text(verdict="helpful-in-project", execution="physical QPU").replace(
            labelled, "IBM Quantum; ibm_torino; 2026-11-14; run date: unknown"
        )
        self.use_report(verdict="helpful-in-project", execution="physical QPU", text=valid_exec_unknown_run)
        self.assertValid()

        # GPU diagnostic message explains duplicate hardware labels.
        dup_gpu = report_text(verdict="planned", execution="classical GPU simulation").replace(
            "Local workstation; NVIDIA RTX 4090 (24 GB); N/A",
            "GPU: RTX 4090; GPU: A100",
        )
        self.use_report(verdict="planned", execution="classical GPU simulation", text=dup_gpu)
        gpu_issues = self.validate()
        self.assertEqual(["GPU_HARDWARE_REQUIRED"], [item.code for item in gpu_issues])
        self.assertIn("duplicate", gpu_issues[0].message)

        # Invalid Verdict + simulator 'unknown' suppresses cascading MISSING_FIELD.
        invalid_verdict_sim = (
            report_text(verdict="planned", execution="ideal simulator")
            .replace("- **Verdict:** planned", "- **Verdict:** Planned")
            .replace(
                "- **Provider, device, and device/calibration date:** N/A",
                "- **Provider, device, and device/calibration date:** unknown",
            )
        )
        self.use_report(verdict="planned", execution="ideal simulator", text=invalid_verdict_sim)
        self.index.write_text(
            index_text(index_row("case-1", verdict="Planned", execution="ideal simulator")),
            encoding="utf-8",
        )
        sim_invalid_issues = self.validate()
        self.assertEqual(["INVALID_VERDICT"], [item.code for item in sim_invalid_issues])

        # Planned simulator with TBD mentions "'unknown' while planned".
        planned_tbd_sim = report_text(verdict="planned", execution="ideal simulator").replace(
            "- **Provider, device, and device/calibration date:** N/A",
            "- **Provider, device, and device/calibration date:** TBD",
        )
        self.use_report(verdict="planned", execution="ideal simulator", text=planned_tbd_sim)
        planned_tbd_issues = self.validate()
        self.assertEqual(["MISSING_FIELD"], [item.code for item in planned_tbd_issues])
        self.assertIn("'unknown' while planned", planned_tbd_issues[0].message)

        # Duplicate QPU provider and device labels emit explicit duplicate diagnostics.
        for dup_val, expected_code in (
            ("Provider: IBM; Provider: AWS; device: ibm_torino; calibration date: 2026-11-14", "QPU_PROVIDER_REQUIRED"),
            ("Provider: IBM; device: ibm_torino; device: ibm_kyoto; calibration date: 2026-11-14", "QPU_DEVICE_REQUIRED"),
        ):
            with self.subTest(dup_val=dup_val):
                text = report_text(verdict="helpful-in-project", execution="physical QPU").replace(labelled, dup_val)
                self.use_report(verdict="helpful-in-project", execution="physical QPU", text=text)
                issues = self.validate()
                self.assertEqual([expected_code], [item.code for item in issues])
                self.assertIn("duplicate", issues[0].message)

        # Unbounded section headings are truncated in WRONG_SECTION diagnostics to prevent output amplification.
        huge_heading = "A" * 5000
        huge_text = f"## {huge_heading}\n- **ID:** case-1\n" + report_text().removeprefix("# Synthetic test report\n\n")
        huge_path = self.write_report("case-1", huge_text)
        _, huge_issues = parse_report(huge_path, display_path="experiments/case-1.md")
        wrong_section = [item for item in huge_issues if item.code == "WRONG_SECTION"]
        self.assertEqual(1, len(wrong_section))
        self.assertLess(len(wrong_section[0].message), 300)
        self.assertIn("...", wrong_section[0].message)

        # Non-printable characters (C0, DEL, C1, Unicode line sep, BiDi controls, lone surrogates) are escaped while printable Unicode stays intact.
        dirty = ValidationIssue(
            "experiments/a\n\x1b[31m\u202e\udc80.md",
            1,
            "INVALID_DATE",
            "bad\r\x07\x7f\x9b\u2028val ≤ —",
        )
        self.assertEqual(
            "experiments/a\\x0a\\x1b[31m\\u202e\\udc80.md:1: INVALID_DATE: bad\\x0d\\x07\\x7f\\x9b\\u2028val ≤ —",
            str(dirty),
        )

    def test_os_independent_io_errors_junctions_bounded_reads_and_composed_placeholder(self):
        # Missing experiments/ directory validates empty placeholder ledgers AND still catches orphan index rows.
        self.experiments.rmdir()
        self.assertValid()
        self.index.write_text(index_text(index_row("case-1")), encoding="utf-8")
        self.assertEqual(["ORPHAN_INDEX_ROW"], [item.code for item in self.validate()])
        self.index.write_text(index_text(), encoding="utf-8")
        self.experiments.mkdir()

        # Composed parse_index() + validate_index() emits exactly one DUPLICATE_INDEX_ROW for duplicate placeholders.
        self.index.write_text(index_text(PLACEHOLDER, PLACEHOLDER), encoding="utf-8")
        entries, parsed_issues = parse_index(self.index, display_path="EXPERIMENTS.md")
        self.assertEqual([], parsed_issues)
        idx_issues = validate_index(self.index, entries, [], self.root, display_path="EXPERIMENTS.md")
        self.assertEqual(["DUPLICATE_INDEX_ROW"], [item.code for item in idx_issues])

        # Windows _check_directory_searchable passes path without appending '/.' (safe for \\?\ extended paths).
        with mock.patch.object(ve.os, "name", "nt"), mock.patch.object(ve.os, "stat") as fake_stat:
            self.assertIsNone(ve._check_directory_searchable(self.root, ".", "repository root"))
            fake_stat.assert_called_once_with(os.fspath(self.root))

        # Windows NTFS junction (IO_REPARSE_TAG_MOUNT_POINT) is rejected without calling iterdir().
        real_root = self.root.resolve(strict=True)
        real_experiments = real_root / "experiments"
        orig_lstat = Path.lstat
        junction_stat = SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_reparse_tag=0xA0000003)

        def junction_experiments_lstat(path_obj):
            if path_obj == real_experiments:
                return junction_stat
            return orig_lstat(path_obj)

        with mock.patch.object(Path, "lstat", junction_experiments_lstat), mock.patch.object(
            Path, "iterdir", side_effect=AssertionError("iterdir must not run on a junction")
        ):
            issues = validate_repository(self.root)
            self.assertEqual(["UNSAFE_REPORT_PATH"], [item.code for item in issues])
            self.assertIn("junction", issues[0].message)

        # experiments.resolve() pointing outside root/experiments is rejected before iterdir().
        outside_dir = self.base / "outside-exp"
        outside_dir.mkdir()
        orig_resolve = Path.resolve

        def escaped_experiments_resolve(path_obj, strict=False):
            if path_obj == real_experiments:
                return outside_dir.resolve(strict=True)
            return orig_resolve(path_obj, strict=strict)

        with mock.patch.object(Path, "resolve", escaped_experiments_resolve), mock.patch.object(
            Path, "iterdir", side_effect=AssertionError("iterdir must not run when experiments escapes root")
        ):
            issues = validate_repository(self.root)
            self.assertEqual(["UNSAFE_REPORT_PATH"], [item.code for item in issues])

        # Junction target in an index link emits UNSAFE_REPORT_PATH via validate_index().
        self.use_report("case-1")
        real_report = real_experiments / "case-1.md"

        def junction_report_lstat(path_obj):
            if path_obj == real_report:
                return junction_stat
            return orig_lstat(path_obj)

        entry = IndexEntry("case-1", "Project", "Q", "ideal simulator", "planned", "experiments/case-1.md", 5)
        blank_entry = IndexEntry("", "Project", "Q", "ideal simulator", "planned", "experiments/case-1.md", 6)
        with mock.patch.object(Path, "lstat", junction_report_lstat):
            issues = validate_index(self.index, [entry], [], self.root)
            self.assertIn("UNSAFE_REPORT_PATH", {item.code for item in issues})

        # OS-independent mocked lstat() OSError (EIO) and PermissionError emit READ_ERROR with detail, no cascades.
        for err_factory in (
            lambda: OSError(errno.EIO, "simulated disk error"),
            lambda: PermissionError(errno.EACCES, "simulated permission denied"),
        ):
            with self.subTest(err=type(err_factory()).__name__):
                def failing_lstat(path_obj):
                    if path_obj == real_report:
                        raise err_factory()
                    return orig_lstat(path_obj)

                with mock.patch.object(Path, "lstat", failing_lstat):
                    self.index.write_text(
                        index_text(
                            index_row("case-1"),
                            "|  | Project | Q | ideal simulator | planned | [case-1](experiments/case-1.md) |",
                        ),
                        encoding="utf-8",
                    )
                    repo_issues = validate_repository(self.root)
                    self.assertEqual(
                        [("EXPERIMENTS.md", "INVALID_INDEX_ROW"), ("experiments/case-1.md", "READ_ERROR")],
                        [(item.path, item.code) for item in repo_issues],
                    )

                    direct_issues = validate_index(self.index, [entry, blank_entry], [], self.root)
                    self.assertEqual(["READ_ERROR", "READ_ERROR"], [item.code for item in direct_issues])
                    self.assertTrue(all("experiments/case-1.md" in item.message for item in direct_issues))

        # Mocked resolve() OSError (EIO) in _load_reports() and _resolve_report_link() emits READ_ERROR without cascades.
        def failing_resolve(path_obj, strict=False):
            if path_obj == real_report:
                raise OSError(errno.EIO, "simulated resolve io error")
            return orig_resolve(path_obj, strict=strict)

        self.index.write_text(index_text(index_row("case-1")), encoding="utf-8")
        with mock.patch.object(Path, "resolve", failing_resolve):
            repo_resolve_issues = validate_repository(self.root)
            self.assertEqual(
                [("experiments/case-1.md", "READ_ERROR")],
                [(item.path, item.code) for item in repo_resolve_issues],
            )
            self.assertIn("simulated resolve io error", repo_resolve_issues[0].message)

            direct_resolve_issues = validate_index(self.index, [entry], [], self.root)
            self.assertEqual(["READ_ERROR"], [item.code for item in direct_resolve_issues])
            self.assertIn("simulated resolve io error", direct_resolve_issues[0].message)

        # Windows invalid-filename lstat() error (winerror=123) falls through as missing target, matching Linux/macOS.
        bad_star_target = real_experiments / "case*1.md"
        win_invalid_err = OSError(errno.EINVAL, "invalid filename")
        win_invalid_err.winerror = 123

        def win123_lstat(path_obj):
            if path_obj == bad_star_target:
                raise win_invalid_err
            return orig_lstat(path_obj)

        star_entry = IndexEntry("case-star", "Project", "Q", "ideal simulator", "planned", "experiments/case*1.md", 5)
        with mock.patch.object(Path, "lstat", win123_lstat):
            star_issues = validate_index(self.index, [star_entry], [], self.root)
            self.assertEqual(["ORPHAN_INDEX_ROW"], [item.code for item in star_issues])

        # Bounded _read_text() allows exact _MAX_FILE_BYTES boundary and rejects oversized files (st_size and stream read).
        report_path = self.experiments / "case-1.md"
        exact_bytes = report_path.read_bytes()
        with mock.patch.object(ve, "_MAX_FILE_BYTES", len(exact_bytes)):
            _, exact_issues = parse_report(report_path, display_path="experiments/case-1.md")
            self.assertEqual([], exact_issues)

        with mock.patch.object(ve, "_MAX_FILE_BYTES", 64):
            _, issues = parse_report(report_path, display_path="experiments/case-1.md")
            self.assertEqual(["READ_ERROR"], [item.code for item in issues])
            self.assertIn("exceeds 64 bytes", issues[0].message)

            zero_size_stat = SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=0)
            with mock.patch.object(ve.os, "fstat", return_value=zero_size_stat):
                _, stream_issues = parse_report(report_path, display_path="experiments/case-1.md")
                self.assertEqual(["READ_ERROR"], [item.code for item in stream_issues])
                self.assertIn("exceeds 64 bytes", stream_issues[0].message)

        # Direct parse_report() on a symlink returns READ_ERROR consistently across platforms.
        sym_report_path = self.experiments / "sym-direct.md"
        try:
            sym_report_path.symlink_to(report_path)
        except OSError:
            pass
        else:
            try:
                _, sym_issues = parse_report(sym_report_path, display_path="experiments/sym-direct.md")
                self.assertEqual(["READ_ERROR"], [item.code for item in sym_issues])
            finally:
                sym_report_path.unlink()

        # Direct parse_report() on a POSIX FIFO fails immediately with READ_ERROR instead of blocking.
        if hasattr(os, "mkfifo"):
            fifo_path = self.experiments / "pipe.md"
            try:
                os.mkfifo(fifo_path)
            except OSError:
                pass
            else:
                try:
                    _, fifo_issues = parse_report(fifo_path, display_path="experiments/pipe.md")
                    self.assertEqual(["READ_ERROR"], [item.code for item in fifo_issues])
                finally:
                    fifo_path.unlink()


class CliTests(RepositoryTestCase):
    def run_cli(self, *arguments, cwd=None, env=None):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *map(str, arguments)],
            cwd=cwd or self.base,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    def test_cli_unicode_output_does_not_crash_on_cp1252_stdout(self):
        self.use_report(text=report_text().replace("**Verdict:** planned", "**Verdict:** α≤β"))
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "cp1252"
        env["PYTHONUTF8"] = "0"
        result = self.run_cli("--root", self.root, env=env)
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertEqual("", result.stderr)
        self.assertIn("INVALID_VERDICT", result.stdout)
        self.assertIn("\\u03b1", result.stdout)
        self.assertIn("\\u2264", result.stdout)

    def test_cli_zero_one_and_argparse_two(self):
        result = self.run_cli("--root", self.root)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("", result.stdout)
        self.use_report(text=report_text().replace("**Verdict:** planned", "**Verdict:** invalid"))
        result = self.run_cli("--root", self.root)
        self.assertEqual(1, result.returncode)
        self.assertIn("INVALID_VERDICT", result.stdout)
        result = self.run_cli("--root")
        self.assertEqual(2, result.returncode)
        self.assertIn("usage:", result.stderr)

    def test_successful_invocation_from_outside_repository_with_explicit_root(self):
        self.use_report()
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        result = self.run_cli("--root", self.root, cwd=elsewhere)
        self.assertEqual(0, result.returncode, result.stderr + result.stdout)

    def test_main_uses_explicit_root_without_changing_working_directory(self):
        self.use_report()
        self.assertEqual(0, main(["--root", str(self.root)]))

    def test_default_root_from_outside_repository(self):
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        result = self.run_cli(cwd=elsewhere)
        self.assertEqual(0, result.returncode, result.stderr + result.stdout)
        self.assertEqual("", result.stdout)


if __name__ == "__main__":
    unittest.main()
