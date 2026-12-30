"""Unit tests for the offline evidence ledger HTML explorer builder."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.build_explorer as be  # noqa: E402
import tools.export_ledger_summary as els  # noqa: E402

DOCS_INDEX = REPO_ROOT / "docs" / "index.html"


def _extract_embedded_json(html_text: str) -> dict:
    match = re.search(
        r'<script id="explorer-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    if not match:
        raise AssertionError("missing embedded explorer-data JSON script block")
    raw = match.group(1).replace(r"<\/", "</").replace(r"<\!--", "<!--")
    return json.loads(raw)


class BuildExplorerTests(unittest.TestCase):
    def test_rendered_html_is_deterministic_and_matches_committed_file(self) -> None:
        first = be.render_explorer_html(REPO_ROOT)
        second = be.render_explorer_html(REPO_ROOT)
        self.assertEqual(first, second)
        self.assertTrue(DOCS_INDEX.is_file(), "docs/index.html must exist")
        committed = DOCS_INDEX.read_text(encoding="utf-8").replace("\r\n", "\n")
        self.assertEqual(committed, first)

        proc = subprocess.run(
            [sys.executable, "-B", "scripts/build_explorer.py", "--check"],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("explorer check OK", proc.stdout)

    def test_strict_offline_csp_and_zero_external_network_dependencies(self) -> None:
        html = DOCS_INDEX.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", html)
        self.assertIn("default-src 'none'", html)
        self.assertIn('name="color-scheme" content="light dark"', html)
        self.assertIn('role="tablist"', html)
        self.assertIn('role="tabpanel"', html)

        urls = set(re.findall(r"https?://[^\s\"'<>]+", html))
        self.assertLessEqual(
            urls,
            {"http://www.w3.org/2000/svg"},
            f"unexpected external URLs in offline explorer: {urls}",
        )

        for forbidden in (
            "<script src=",
            '<link rel="stylesheet"',
            "fetch(",
            "XMLHttpRequest",
            "WebSocket",
            "/" + "workspace/",
            "/" + "home/",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, html)

        for required_marker in (
            "quantum_advantage_claimed: false",
            "human_review_verified_by_tool: false",
            "offline_deterministic_build: true",
            "zero_external_cdn: true",
            "#f6f4ee",
            "#0b0e14",
        ):
            with self.subTest(marker=required_marker):
                self.assertIn(required_marker, html)

    def test_embedded_data_matches_repository_ledger_and_receipts(self) -> None:
        html = DOCS_INDEX.read_text(encoding="utf-8")
        data = _extract_embedded_json(html)
        expected_summary, issues = els.build_summary(REPO_ROOT)
        self.assertEqual(issues, [])
        self.assertEqual(data["ledger_summary"], expected_summary)

        exp_ids = [item["id"] for item in data["experiments"]]
        self.assertEqual(exp_ids, ["EXP-001", "EXP-002", "EXP-003", "EXP-004"])
        self.assertEqual(len(data["candidates"]), 4)
        self.assertEqual(len(data["reviews"]), 2)
        self.assertTrue(data["scope_inventory"]["present"])
        self.assertGreater(data["scope_inventory"]["frozen_evidence_count"], 0)

        # Spot-check real numbers directly against frozen receipts
        exp1_raw = json.loads((REPO_ROOT / "experiments" / "EXP-001" / "results.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            data["robotics"]["exp001"]["milp_highs"]["median_time_ms"],
            exp1_raw["milp_highs_summary"]["median_solve_time_s"] * 1000.0,
            places=2,
        )

        exp3_raw = json.loads((REPO_ROOT / "experiments" / "EXP-003" / "results.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            data["robotics"]["exp003"]["part_a"]["linear-extrap/p3"]["10"]["tabu_ratio"],
            exp3_raw["summary"]["quantum"]["linear-extrap/p3"]["part_a"]["10"]["ratio"]["tabu"]["median"],
            places=4,
        )

        exp4_raw = json.loads((REPO_ROOT / "experiments" / "EXP-004" / "results.json").read_text(encoding="utf-8"))
        uccgsd2_cas8 = next(
            row for row in data["chemistry"]["vqe_matrix"] if row["ansatz"] == "uccgsd2" and row["space"] == "cas8"
        )
        self.assertTrue(uccgsd2_cas8["ideal_passed"])
        self.assertFalse(uccgsd2_cas8["noisy_passed"])
        self.assertAlmostEqual(
            uccgsd2_cas8["per_geometry"]["f00"]["noisy_err_mha"],
            exp4_raw["scoring"]["ansatze"]["uccgsd2"]["active_spaces"]["cas8"]["primary_noisy"]["per_geometry"]["f00"][
                "mean_error_mha"
            ],
            places=3,
        )

    def test_cli_write_check_stale_missing_and_unsafe_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            out = tmp / "explorer.html"

            write_proc = subprocess.run(
                [sys.executable, "-B", "scripts/build_explorer.py", "--out", str(out)],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(write_proc.returncode, 0, write_proc.stderr)
            self.assertEqual(
                hashlib.sha256(out.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest(),
                hashlib.sha256(DOCS_INDEX.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest(),
            )

            ok_proc = subprocess.run(
                [sys.executable, "-B", "scripts/build_explorer.py", "--check", "--out", str(out)],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)

            out.write_text(out.read_text(encoding="utf-8") + "<!-- drift -->\n", encoding="utf-8")
            stale_proc = subprocess.run(
                [sys.executable, "-B", "scripts/build_explorer.py", "--check", "--out", str(out)],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(stale_proc.returncode, 1)
            self.assertIn("stale", stale_proc.stderr)

            missing_proc = subprocess.run(
                [sys.executable, "-B", "scripts/build_explorer.py", "--check", "--out", str(tmp / "missing.html")],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(missing_proc.returncode, 1)
            self.assertIn("missing", missing_proc.stderr)

            subdir = tmp / "subdir"
            subdir.mkdir()
            dir_proc = subprocess.run(
                [sys.executable, "-B", "scripts/build_explorer.py", "--check", "--out", str(subdir)],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(dir_proc.returncode, 2)

            if os.name != "nt":
                link = tmp / "link.html"
                os.symlink(out, link)
                sym_write = subprocess.run(
                    [sys.executable, "-B", "scripts/build_explorer.py", "--out", str(link)],
                    cwd=REPO_ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(sym_write.returncode, 2)
                sym_check = subprocess.run(
                    [sys.executable, "-B", "scripts/build_explorer.py", "--check", "--out", str(link)],
                    cwd=REPO_ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(sym_check.returncode, 2)

    def test_empty_valid_ledger_renders_and_invalid_ledger_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            (tmp / "experiments").mkdir()
            (tmp / "EXPERIMENTS.md").write_text(
                "# Experiment index\n\n"
                "| ID | Project | Question | Execution | Verdict | Report |\n"
                "| --- | --- | --- | --- | --- | --- |\n"
                "| — | — | No experiment runs recorded | — | — | — |\n",
                encoding="utf-8",
            )
            (tmp / "CANDIDATES.md").write_text(
                "# Candidates\n\n"
                "| Candidate | Project | Possible quantum approach | Classical comparison | Current state |\n"
                "| --- | --- | --- | --- | --- |\n"
                "| Sample | demo | QAOA | HiGHS | Untested |\n",
                encoding="utf-8",
            )
            html = be.render_explorer_html(tmp)
            data = _extract_embedded_json(html)
            self.assertEqual(data["experiments"], [])
            self.assertFalse(data["robotics"]["present"])
            self.assertFalse(data["chemistry"]["present"])
            self.assertEqual(len(data["candidates"]), 1)

            # Corrupt EXPERIMENTS.md so validation fails closed
            (tmp / "EXPERIMENTS.md").write_text("# Broken\n", encoding="utf-8")
            with self.assertRaises(be.ExplorerBuildError):
                be.render_explorer_html(tmp)

    def test_embedded_js_passes_syntax_check_when_node_is_installed(self) -> None:
        node = shutil.which("node")
        if node is None:
            return
        html = DOCS_INDEX.read_text(encoding="utf-8")
        scripts = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
        self.assertTrue(scripts, "expected inline explorer script block")
        proc = subprocess.run(
            [node, "--check"],
            input=scripts[-1],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
