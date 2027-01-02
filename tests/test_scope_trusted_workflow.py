"""Static and simulated checks for the additive `scope-trusted` CI job.

The job lives in `.github/workflows/validate.yml` as plain shell. These tests read
that YAML directly, assert the isolation and pinned-action properties, and then
run the bootstrap gate step against the real base commit
`0453fd7305927d69190542c798cf8c2de0f14f00` (schema 2) plus a set of deliberately
widened variations that must fail.  Bash simulations are skipped off Linux.
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "validate.yml"
BOOTSTRAP_BASE = "0453fd7305927d69190542c798cf8c2de0f14f00"
CHECKER = "tools/check_scope_drift.py"
BASELINE = "scope-baseline.json"
CHECKOUT_SHA = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
SETUP_PYTHON_SHA = "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"
RUN_STEP = "Run the trusted base checker against the pull request tree"
GATE_STEP = "Fail on trusted base findings except the one-time schema transition"
BASELINE_STEP = "Require the committed baseline to match a fresh generation"


def _read_workflow_text():
    return WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")


def _job_block(text, job_id):
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.rstrip() == f"  {job_id}:":
            start = index
            break
    if start is None:
        raise AssertionError(f"job {job_id!r} not found in {WORKFLOW}")
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if re.match(r"^  [A-Za-z0-9_-]+:", lines[index]):
            end = index
            break
    return lines[start:end]


def _step_block(job_lines, step_name):
    start = None
    for index, line in enumerate(job_lines):
        match = re.match(r"^      - name: (.+)$", line)
        if match and match.group(1).strip() == step_name:
            start = index
            break
    if start is None:
        raise AssertionError(f"step {step_name!r} not found")
    end = len(job_lines)
    for index in range(start + 1, len(job_lines)):
        if re.match(r"^      - name: ", job_lines[index]):
            end = index
            break
    return job_lines[start:end]


def _step_run_script(step_lines):
    for index, line in enumerate(step_lines):
        if line.rstrip() == "        run: |":
            break
    else:
        raise AssertionError("step has no block `run: |`")
    script = []
    for line in step_lines[index + 1 :]:
        if not line.strip():
            script.append("")
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= 8:
            break
        if indent < 10:
            raise AssertionError(f"unexpected block indentation: {line!r}")
        script.append(line[10:])
    while script and not script[-1]:
        script.pop()
    return "\n".join(script) + "\n"


def _python_shim(directory):
    bindir = Path(directory) / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    shim = bindir / "python"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    shim.chmod(0o755)
    return bindir


def _script_env(tmp, extra=None):
    environment = dict(os.environ)
    bindir = _python_shim(tmp)
    environment["PATH"] = f"{bindir}{os.pathsep}{environment.get('PATH', '')}"
    environment["RUNNER_TEMP"] = str(tmp)
    environment["GITHUB_SHA"] = "a" * 40
    if extra:
        environment.update(extra)
    return environment


def _run_script(script, tmp, extra_env=None):
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=str(tmp),
        env=_script_env(tmp, extra_env),
        capture_output=True,
        text=True,
        check=False,
    )


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class WorkflowShapeTests(unittest.TestCase):
    def setUp(self):
        self.text = _read_workflow_text()
        self.job = _job_block(self.text, "scope-trusted")

    def test_job_is_additive_and_pull_request_only(self):
        self.assertIn("    if: github.event_name == 'pull_request'", self.job)
        self.assertIn("  validate:", self.text)
        self.assertIn("  validate-exp004-tier0:", self.text)

    def test_no_write_permissions(self):
        self.assertIn("    permissions:", self.job)
        index = self.job.index("    permissions:")
        entries = []
        for line in self.job[index + 1 :]:
            if not line.strip():
                continue
            if len(line) - len(line.lstrip(" ")) <= 4:
                break
            entries.append(line.strip())
        self.assertEqual(entries, ["contents: read"])
        self.assertNotIn("write", "\n".join(entries))

    def test_pinned_actions_and_full_history(self):
        text = "\n".join(self.job)
        self.assertIn(f"uses: {CHECKOUT_SHA} # v7.0.1", text)
        self.assertIn(f"uses: {SETUP_PYTHON_SHA} # v7.1.0", text)
        self.assertIn("          fetch-depth: 0", text)
        self.assertIn("          persist-credentials: false", text)
        self.assertIn('          python-version: "3.12"', text)
        self.assertIn('test "$(git --no-replace-objects rev-parse --is-shallow-repository)" = false', text)

    def test_checker_invocations_are_isolated(self):
        invocations = [
            re.sub(r"^run:\s+", "", line.strip())
            for line in self.job
            if "check_scope_drift.py" in line and "python" in line
        ]
        self.assertGreaterEqual(len(invocations), 4)
        for line in invocations:
            self.assertRegex(line, r"^python -I ")
            self.assertNotIn("python3 ", line)
            self.assertNotIn("-m ", line)
        self.assertNotIn("PYTHONPATH", "\n".join(self.job))
        self.assertNotIn("pip install", "\n".join(self.job))

    def test_trusted_extraction_uses_the_base_sha(self):
        text = "\n".join(self.job)
        self.assertIn("PR_BASE_SHA: ${{ github.event.pull_request.base.sha }}", text)
        self.assertIn("[0-9a-f]{40}", text)
        self.assertIn("rev-parse --verify --quiet", text)
        self.assertIn("merge-base --is-ancestor", text)
        self.assertIn(f'cat-file blob "$PR_BASE_SHA:{CHECKER}"', text)
        self.assertIn(f'cat-file blob "$PR_BASE_SHA:{BASELINE}"', text)
        self.assertIn("--baseline \"$trusted/scope-baseline.json\"", text)

    def test_every_git_call_disables_replace_objects(self):
        calls = 0
        for line in self.job:
            if re.search(r"(^|\s|\$\()git\s", line):
                calls += 1
                self.assertIn("--no-replace-objects", line, line)
        self.assertGreaterEqual(calls, 4)

    def test_pr_checker_uses_full_sha_without_strict(self):
        text = "\n".join(self.job)
        self.assertIn('--baseline-ref "$GITHUB_SHA"', text)
        for line in self.job:
            if "--baseline-ref" in line:
                self.assertNotIn("--strict", line)
        self.assertIn("python -I tools/check_scope_drift.py --root . --strict", text)

    def test_regeneration_compares_everything_but_timestamps(self):
        script = _step_run_script(_step_block(self.job, BASELINE_STEP))
        self.assertIn('--baseline "$regenerated" --write-baseline', script)
        self.assertIn('baseline.pop("generated_at_utc", None)', script)
        self.assertIn('baseline.pop("head_commit_at_generation", None)', script)
        self.assertIn("raise SystemExit(1)", script)

    def test_existing_validate_job_is_untouched(self):
        try:
            committed = subprocess.run(
                ["git", "--no-replace-objects", "show", "HEAD:.github/workflows/validate.yml"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
        except (FileNotFoundError, OSError):
            self.skipTest("git is not available")
        if committed.returncode != 0:
            self.skipTest("committed workflow is not readable in this checkout")
        committed_text = committed.stdout.replace("\r\n", "\n")
        self.assertEqual(
            _job_block(committed_text, "validate"), _job_block(self.text, "validate")
        )
        self.assertIn(
            "run: python tools/check_scope_drift.py --root .",
            "\n".join(_job_block(self.text, "validate")),
        )


@unittest.skipUnless(sys.platform.startswith("linux"), "shell simulation needs Linux bash and an LF checkout")
class GateSimulationTests(unittest.TestCase):
    def setUp(self):
        text = _read_workflow_text()
        job = _job_block(text, "scope-trusted")
        self.run_script = _step_run_script(_step_block(job, RUN_STEP))
        self.gate_script = _step_run_script(_step_block(job, GATE_STEP))
        self.tmp_manager = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_manager.cleanup)
        self.tmp = Path(self.tmp_manager.name)
        self.trusted = self.tmp / "scope-trusted"
        self.trusted.mkdir(parents=True)

    def _write_inputs(self, status, base_schema, head_schema, output, baseline_schema=2):
        _write(self.trusted / "base-status", f"{status}\n")
        _write(self.trusted / "base-schema", f"{base_schema}\n")
        _write(self.trusted / "head-schema", f"{head_schema}\n")
        _write(self.trusted / "base-output", output)
        _write(
            self.trusted / "scope-baseline.json",
            '{{"schema_version": {0}, "protected_files": {{"{1}": "{2}"}}}}\n'.format(
                baseline_schema, CHECKER, "0" * 64
            ),
        )

    def _gate(self):
        return _run_script(self.gate_script, self.tmp)

    def _checker_modified_output(self):
        return (
            "Scope drift check: root=. baseline=scope-baseline.json\n"
            "FAIL (1):\n"
            f"  - [checker-modified] {CHECKER}: scope checker changed since baseline; review the diff\n"
            "REVIEW (1):\n"
            "  - [file-changed] README.md: changed since baseline\n"
            "Result: 1 failure(s), 1 review item(s).\n"
        )

    def test_run_step_captures_expected_exit_one_under_bash_e(self):
        _write(
            self.trusted / "check_scope_drift.py",
            "import sys\n"
            "print('FAIL (1):')\n"
            "print('  - [checker-modified] tools/check_scope_drift.py: changed')\n"
            "print('checker-stderr-sentinel', file=sys.stderr)\n"
            "sys.exit(1)\n",
        )
        result = _run_script(self.run_script, self.tmp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.trusted / "base-status").read_text(encoding="utf-8").strip(), "1")
        output = (self.trusted / "base-output").read_text(encoding="utf-8")
        self.assertIn("FAIL (1):", output)
        self.assertIn("checker-stderr-sentinel", output)
        self.assertIn("FAIL (1):", result.stdout)
        self.assertIn("checker-stderr-sentinel", result.stdout)

    def test_run_step_script_does_not_abort_on_exit_one(self):
        self.assertIn("status=0", self.run_script)
        self.assertRegex(
            self.run_script,
            r"python -I \"\$trusted/check_scope_drift\.py\"[^\n]*\|\| status=\$\?",
        )

    def test_clean_base_check_passes(self):
        self._write_inputs(0, 2, 3, "Scope drift check: no findings\nResult: 0 failure(s), 0 review item(s).\n")
        result = self._gate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("no failures", result.stdout)

    def test_narrow_bootstrap_allowance_accepts_the_one_failure(self):
        self._write_inputs(1, 2, 3, self._checker_modified_output())
        result = self._gate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Bootstrap allowance", result.stdout)

    def test_allowance_rejects_a_second_failure(self):
        output = self._checker_modified_output().replace("FAIL (1):", "FAIL (2):").replace(
            "REVIEW (1):",
            f"  - [file-removed] {CHECKER}: baseline file is missing\nREVIEW (1):",
        )
        self._write_inputs(1, 2, 3, output)
        result = self._gate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("2 failure(s)", result.stderr)

    def test_allowance_rejects_a_different_failure_code(self):
        output = self._checker_modified_output().replace("[checker-modified]", "[file-removed]")
        self._write_inputs(1, 2, 3, output)
        result = self._gate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("[file-removed]", result.stderr)

    def test_allowance_is_not_used_once_the_base_is_schema_3(self):
        self._write_inputs(1, 3, 3, self._checker_modified_output())
        result = self._gate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checker-modified", result.stderr)

    def test_allowance_requires_a_schema_3_head_checker(self):
        self._write_inputs(1, 2, 2, self._checker_modified_output())
        self.assertNotEqual(self._gate().returncode, 0)

    def test_allowance_requires_a_schema_2_base_baseline(self):
        self._write_inputs(1, 2, 3, self._checker_modified_output(), baseline_schema=3)
        self.assertNotEqual(self._gate().returncode, 0)

    def test_incomplete_run_fails_even_during_the_transition(self):
        self._write_inputs(2, 2, 3, "Scope check incomplete: git ls-files failed\n")
        result = self._gate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not complete", result.stderr)

    def test_exit_one_without_a_parsed_fail_section_fails(self):
        self._write_inputs(1, 2, 3, "REVIEW (1):\n  - [file-changed] README.md: changed\n")
        self.assertNotEqual(self._gate().returncode, 0)

    def test_exit_zero_with_printed_failures_fails(self):
        self._write_inputs(0, 2, 3, self._checker_modified_output())
        self.assertNotEqual(self._gate().returncode, 0)

    def test_real_base_0453_output_matches_the_allowance(self):
        available = subprocess.run(
            ["git", "--no-replace-objects", "cat-file", "-e", f"{BOOTSTRAP_BASE}^{{commit}}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if available.returncode != 0:
            self.skipTest(f"base commit {BOOTSTRAP_BASE} is not reachable in this checkout")
        checker = self.trusted / "check_scope_drift.py"
        baseline = self.trusted / "scope-baseline.json"
        for path, destination in ((CHECKER, checker), (BASELINE, baseline)):
            result = subprocess.run(
                ["git", "--no-replace-objects", "cat-file", "blob", f"{BOOTSTRAP_BASE}:{path}"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            destination.write_bytes(result.stdout)
        self.assertIn(b"SCHEMA_VERSION = 2", checker.read_bytes())

        run = subprocess.run(
            [
                sys.executable,
                "-I",
                str(checker),
                "--root",
                str(REPO_ROOT),
                "--baseline",
                str(baseline),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        fail_lines = []
        in_fail_section = False
        for line in (run.stdout + run.stderr).splitlines():
            if line.startswith("FAIL ("):
                in_fail_section = True
                continue
            if line.startswith("REVIEW ("):
                in_fail_section = False
                continue
            if in_fail_section and line.startswith("  - ["):
                fail_lines.append(line)
        self.assertEqual(len(fail_lines), 1, run.stdout)
        self.assertRegex(
            fail_lines[0],
            r"^  - \[checker-modified\] tools/check_scope_drift\.py: ",
        )

        base_schema = re.search(rb"(?m)^SCHEMA_VERSION = (\d+)$", checker.read_bytes()).group(1).decode()
        head_schema = re.search(
            r"(?m)^SCHEMA_VERSION = (\d+)$", (REPO_ROOT / CHECKER).read_text(encoding="utf-8")
        ).group(1)
        self._write_inputs(run.returncode, base_schema, head_schema, run.stdout + run.stderr, baseline_schema=2)
        gate = self._gate()
        self.assertEqual(gate.returncode, 0, gate.stderr)
        self.assertIn("Bootstrap allowance", gate.stdout)


if __name__ == "__main__":
    unittest.main()
