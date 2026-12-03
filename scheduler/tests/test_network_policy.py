"""Runner link-policy contracts without Docker, Chakra, or simulator binaries."""

import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from astra import run


class NetworkPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def invoke(self, arguments=(), revision="revision analytical-python-scheduler-v1"):
        output_dir = self.root / "output"
        revision_file = self.root / "revision"
        if revision is not None:
            revision_file.write_text(revision)
        elif revision_file.exists():
            revision_file.unlink()
        real_path = Path

        def path(value):
            return (
                revision_file
                if value == "/opt/astra-sim-revision"
                else real_path(value)
            )

        def simulate(command, **kwargs):
            kwargs["stdout"].write(
                "sys[0] finished, 100 cycles, exposed communication 0 cycles.\n"
                "sys[1] finished, 100 cycles, exposed communication 0 cycles.\n"
            )
            for rank in range(2):
                (kwargs["cwd"] / f"event_timing.rank{rank}.log").write_text("")
            return subprocess.CompletedProcess(command, 0)

        self.child = Mock(side_effect=simulate)
        self.convert = Mock()
        self.config = Mock()
        self.config.directory = Path("two_rank")
        self.config.summary.return_value = {}
        self.stderr = io.StringIO()
        converter = types.ModuleType("tracegen.spec_to_chakra")
        converter.convert_trace = self.convert
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    sys,
                    "argv",
                    [
                        "astra.run",
                        "--output-dir",
                        str(output_dir),
                        *arguments,
                    ],
                )
            )
            stack.enter_context(patch.object(run, "Path", side_effect=path))
            stack.enter_context(
                patch.object(run, "load_config", return_value=self.config)
            )
            stack.enter_context(
                patch.object(run.shutil, "which", return_value="/mock/astra")
            )
            stack.enter_context(patch.object(run.subprocess, "run", self.child))
            stack.enter_context(
                patch.object(run, "write_event_timings", return_value=({}, []))
            )
            stack.enter_context(patch.object(run, "save_gantt"))
            stack.enter_context(
                patch.dict(sys.modules, {"tracegen.spec_to_chakra": converter})
            )
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(self.stderr))
            run.main()
        return json.loads((output_dir / "summary.json").read_text())

    def assert_rejected(self, arguments, revision, message):
        with self.assertRaises(SystemExit) as error:
            self.invoke(arguments, revision)
        self.assertEqual(error.exception.code, 2)
        self.assertIn(message, self.stderr.getvalue())
        self.assertFalse((self.root / "output").exists())
        self.child.assert_not_called()
        self.convert.assert_not_called()
        self.config.write_to.assert_not_called()

    def test_default_fifo_rejects_old_or_missing_bridge(self):
        for revision in (None, "old revision event-timing-v1"):
            with self.subTest(revision=revision):
                self.assert_rejected([], revision, "analytical-python-scheduler-v1")

    def test_default_fifo_uses_python_and_overrides_parent(self):
        for revision in ("revision analytical-python-scheduler-v1",):
            with (
                self.subTest(revision=revision),
                tempfile.TemporaryDirectory() as directory,
            ):
                self.root = Path(directory)
                with patch.dict(os.environ, {"ASTRA_NETWORK_POLICY": "ljf"}):
                    summary = self.invoke(revision=revision)
                    self.assertEqual(os.environ["ASTRA_NETWORK_POLICY"], "ljf")
                self.assertEqual(summary["network_policy"], "fifo")
                self.assertEqual(summary["network_scheduler_implementation"], "python")
                self.assertEqual(summary["status"], "completed")
                self.assertEqual(
                    self.child.call_args.kwargs["env"]["ASTRA_NETWORK_POLICY"], "fifo"
                )

    def test_network_policy_is_independent_of_compute_policy(self):
        for network_policy in ("fifo", "sjf", "ljf"):
            with (
                self.subTest(network_policy=network_policy),
                tempfile.TemporaryDirectory() as directory,
            ):
                self.root = Path(directory)
                with patch.dict(
                    os.environ, {"ASTRA_NETWORK_POLICY": "invalid-inherited"}
                ):
                    summary = self.invoke(
                        ["--network-policy", network_policy, "--policy", "none"]
                    )
                    self.assertEqual(
                        os.environ["ASTRA_NETWORK_POLICY"], "invalid-inherited"
                    )
                self.assertEqual(summary["network_policy"], network_policy)
                self.assertEqual(
                    self.child.call_args.kwargs["env"]["ASTRA_SCHEDULER_PATH"],
                    str(Path(run.__file__).resolve().parents[1]),
                )
                self.assertEqual(summary["scheduling_policy"], "none")
                self.assertEqual(
                    self.child.call_args.kwargs["env"]["ASTRA_NETWORK_POLICY"],
                    network_policy,
                )

    def test_non_fifo_requires_capability_before_creating_output(self):
        for policy in ("sjf", "ljf"):
            for revision in (None, "old revision event-timing-v1"):
                with self.subTest(policy=policy, revision=revision):
                    self.assert_rejected(
                        ["--network-policy", policy], revision, "docker compose build"
                    )
                    self.assertIn(
                        "analytical-python-scheduler-v1", self.stderr.getvalue()
                    )

    def test_unaware_rejects_non_fifo_even_with_capability(self):
        for policy in ("sjf", "ljf"):
            with self.subTest(policy=policy):
                self.assert_rejected(
                    ["--backend", "congestion-unaware", "--network-policy", policy],
                    "analytical-python-scheduler-v1",
                    "requires --backend congestion-aware",
                )

    def test_unaware_records_fifo_and_does_not_inherit_network_policy(self):
        with patch.dict(os.environ, {"ASTRA_NETWORK_POLICY": "sjf"}):
            summary = self.invoke(["--backend", "congestion-unaware"], revision=None)
        self.assertEqual(summary["network_policy"], "fifo")
        self.assertEqual(
            self.child.call_args.kwargs["env"]["ASTRA_NETWORK_POLICY"], "fifo"
        )

    def test_aging_is_accepted_as_network_policy_with_timestamp_backend(self):
        summary = self.invoke(
            ["--network-policy", "sjf-w-aging", "--policy", "none"],
            revision="analytical-python-scheduler-v1+network-queue-timestamps-v1",
        )
        self.assertEqual(summary["network_policy"], "sjf-w-aging")
        self.assertEqual(summary["scheduling_policy"], "none")
        self.assertEqual(
            self.child.call_args.kwargs["env"]["ASTRA_NETWORK_POLICY"], "sjf-w-aging"
        )

    def test_aging_rejects_backend_without_timestamp_capability(self):
        self.assert_rejected(
            ["--network-policy", "sjf-w-aging"],
            "analytical-python-scheduler-v1",
            "requires network-queue-timestamps-v1",
        )

    def test_aging_cannot_be_selected_as_compute_policy(self):
        self.assert_rejected(["--policy", "sjf-w-aging"], None, "invalid choice")

    def test_invalid_policy_is_rejected_by_cli(self):
        self.assert_rejected(["--network-policy", "random"], None, "invalid choice")


if __name__ == "__main__":
    unittest.main()
