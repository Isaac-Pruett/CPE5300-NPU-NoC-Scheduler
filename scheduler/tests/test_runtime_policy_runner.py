"""Runner policy validation and CLI integration (use the rebuilt Docker image).

Run: python -m unittest discover -s tests -p test_runtime_policy_runner.py -v
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from astra import run
from workloads.prefill_decode_many import build_prefill_decode_many

ROOT = Path(__file__).resolve().parents[1]
REVISION = Path("/opt/astra-sim-revision")
COMPUTE_MARKER = "runtime-compute-policy-v1"
NETWORK_MARKER = "runtime-network-policy-v1"
PHASE_MARKER = "astra-transfer-phase-v1"
ALL_MARKERS = "+".join((COMPUTE_MARKER, NETWORK_MARKER, PHASE_MARKER))
WORKLOAD = {
    "requests_num": 7,
    "request_interval_us": 2,
    "decode_tokens": 2,
    "prefill_compute_us": 11,
    "decode_compute_us": 3,
    "prefill_bytes": 2048,
    "decode_bytes": 64,
}
POLICY_PAIRS = tuple(
    (compute, network)
    for compute in ("none", "sjf")
    for network in ("fifo", "app-layer-criticality")
)


def arguments(output, compute, network):
    options = [
        "--workload",
        "prefill-decode-many",
        "--config-dir",
        "generic_8rank",
        "--policy",
        compute,
        "--network-policy",
        network,
        "--output-dir",
        str(output),
        "--timeout",
        "30",
    ]
    for name, value in WORKLOAD.items():
        options.extend(["--" + name.replace("_", "-"), str(value)])
    return options


@contextlib.contextmanager
def revision_contents(contents):
    # Patch only the marker file: config YAML/JSON must still use real Path I/O.
    real_read = Path.read_text
    real_exists = Path.exists

    def read(path, *args, **kwargs):
        if path == REVISION:
            return contents
        return real_read(path, *args, **kwargs)

    def exists(path):
        return path == REVISION or real_exists(path)

    with (
        patch.object(Path, "read_text", autospec=True, side_effect=read),
        patch.object(Path, "exists", autospec=True, side_effect=exists),
    ):
        yield


class RuntimePolicyAssertions:
    def assert_metadata_and_graph(self, output, compute, network):
        summary = json.loads((output / "summary.json").read_text())
        trace = json.loads((output / "events.json").read_text())
        original = build_prefill_decode_many(**WORKLOAD).to_dict()
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["returncode"], 0)
        self.assertEqual(summary["scheduling_policy"], compute)
        self.assertEqual(summary["network_policy"], network)
        self.assertEqual(
            summary["compute_scheduler_implementation"],
            "native" if compute == "none" else "astra_ready_queue",
        )
        self.assertEqual(
            summary["network_scheduler_implementation"],
            "native" if network == "fifo" else "python",
        )
        expected_parameters = {
            **original["parameters"],
            "scheduling_policy": compute,
            "compute_scheduling_mode": "native" if compute == "none" else "runtime",
        }
        self.assertEqual(trace["parameters"], expected_parameters)
        self.assertEqual(summary["parameters"], expected_parameters)
        self.assertNotIn("compute_schedule", trace["parameters"])
        self.assertEqual(trace, {**original, "parameters": expected_parameters})
        self.assertEqual(trace["num_ranks"], 8)
        self.assertEqual(set(summary["ranks"]), {str(rank) for rank in range(8)})
        return summary


class RuntimePolicyValidationTests(RuntimePolicyAssertions, unittest.TestCase):
    def assert_rejected(
        self, compute, network, revision, message, *, binary="/fake/astra", backend=None
    ):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "not-created" / "run"
            options = arguments(output, compute, network)
            if backend:
                options.extend(["--backend", backend])
            error = io.StringIO()
            with (
                revision_contents(revision),
                patch.object(sys, "argv", ["astra.run", *options]),
                patch.object(run.shutil, "which", return_value=binary) as which,
                patch.object(run.subprocess, "run") as simulate,
                patch.object(
                    run,
                    "apply_schedule",
                    side_effect=AssertionError("offline scheduling"),
                ),
                contextlib.redirect_stderr(error),
                self.assertRaises(SystemExit) as raised,
            ):
                run.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(message, error.getvalue())
            self.assertNotIn("Traceback", error.getvalue())
            self.assertFalse(
                output.parent.exists(), "validation created output directories"
            )
            simulate.assert_not_called()
            return error.getvalue(), which

    def test_old_binary_rejects_runtime_compute_including_fifo(self):
        for compute in ("fifo", "sjf", "app-layer-criticality"):
            with self.subTest(compute=compute):
                error, which = self.assert_rejected(
                    compute,
                    "fifo",
                    "old+event-timing-v1+arrivals-v1",
                    COMPUTE_MARKER,
                )
                which.assert_called_once_with(run.BINARIES["congestion-aware"])
                self.assertIn("docker compose build", error)
                self.assertNotIn(NETWORK_MARKER, error)

    def test_network_requires_both_markers_independently(self):
        for revision, missing in (
            ("old", (NETWORK_MARKER, PHASE_MARKER)),
            (NETWORK_MARKER, (PHASE_MARKER,)),
            (PHASE_MARKER, (NETWORK_MARKER,)),
        ):
            with self.subTest(revision=revision):
                error, which = self.assert_rejected(
                    "none",
                    "sjf",
                    revision,
                    missing[0],
                )
                which.assert_called_once()
                for marker in missing:
                    self.assertIn(marker, error)
                self.assertNotIn(COMPUTE_MARKER, error)
                for marker in (NETWORK_MARKER, PHASE_MARKER):
                    if marker not in missing:
                        self.assertNotIn(marker, error)

    def test_combined_policies_require_all_three_markers(self):
        for missing in (COMPUTE_MARKER, NETWORK_MARKER, PHASE_MARKER):
            with self.subTest(missing=missing):
                revision = ALL_MARKERS.replace(missing, "")
                _, which = self.assert_rejected("sjf", "sjf", revision, missing)
                which.assert_called_once()

    def test_binary_lookup_precedes_capability_rejection(self):
        error, which = self.assert_rejected(
            "sjf",
            "sjf",
            "old",
            "ASTRA-sim binary missing",
            binary=None,
        )
        which.assert_called_once()
        self.assertNotIn("rebuild with", error)

    def test_non_fifo_network_rejects_congestion_unaware_before_binary_lookup(self):
        for compute in ("none", "sjf"):
            for network in ("sjf", "app-layer-criticality"):
                with self.subTest(compute=compute, network=network):
                    _, which = self.assert_rejected(
                        compute,
                        network,
                        ALL_MARKERS,
                        "requires --backend congestion-aware",
                        backend="congestion-unaware",
                    )
                    which.assert_not_called()

    def test_environment_overrides_metadata_and_original_graph(self):
        inherited = {
            "ASTRA_COMPUTE_POLICY": "invalid-inherited-compute",
            "ASTRA_NETWORK_POLICY": "invalid-inherited-network",
            "ASTRA_SCHEDULER_PATH": "/missing/inherited/scheduler",
            "ASTRA_POLICY_EVENTS": "/missing/inherited/events.json",
            "ASTRA_EVENT_TIMING_DIR": "/missing/inherited/timing",
        }
        for compute, network in POLICY_PAIRS:
            with (
                self.subTest(compute=compute, network=network),
                tempfile.TemporaryDirectory() as temporary,
            ):
                output = Path(temporary) / "run"

                def simulate(command, **kwargs):
                    environment = kwargs["env"]
                    self.assertEqual(environment["ASTRA_COMPUTE_POLICY"], compute)
                    self.assertEqual(environment["ASTRA_NETWORK_POLICY"], network)
                    self.assertEqual(environment["ASTRA_SCHEDULER_PATH"], str(ROOT))
                    self.assertEqual(
                        environment["ASTRA_POLICY_EVENTS"], str(output / "events.json")
                    )
                    self.assertEqual(environment["ASTRA_EVENT_TIMING_DIR"], str(output))
                    self.assertEqual(kwargs["cwd"], output)
                    self.assertEqual(kwargs["timeout"], 30)
                    self.assertEqual(command[0], "/fake/astra")
                    self.assertTrue((output / "events.json").is_file())
                    for rank in range(8):
                        (output / f"event_timing.rank{rank}.log").write_text("")
                    return subprocess.CompletedProcess(command, 0)

                with (
                    # Native compute + FIFO network must work without policy markers.
                    revision_contents(
                        "old" if (compute, network) == ("none", "fifo") else ALL_MARKERS
                    ),
                    patch.dict(os.environ, inherited),
                    patch.object(
                        sys, "argv", ["astra.run", *arguments(output, compute, network)]
                    ),
                    patch.object(run.shutil, "which", return_value="/fake/astra"),
                    patch.object(
                        run.subprocess, "run", side_effect=simulate
                    ) as execute,
                    patch.object(
                        run,
                        "apply_schedule",
                        side_effect=AssertionError("offline scheduling"),
                    ),
                    patch.object(
                        run,
                        "completed_ranks",
                        return_value={
                            str(rank): {"cycles": 100000} for rank in range(8)
                        },
                    ),
                    patch.object(run, "write_event_timings", return_value=({}, [])),
                    patch.object(run, "save_gantt"),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    run.main()
                    for name, value in inherited.items():
                        self.assertEqual(
                            os.environ[name],
                            value,
                            "runner mutated inherited environment",
                        )
                execute.assert_called_once()
                self.assert_metadata_and_graph(output, compute, network)


class RuntimePolicyCLIIntegrationTests(RuntimePolicyAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        revision = REVISION.read_text() if REVISION.is_file() else ""
        if not all(
            marker in revision
            for marker in (COMPUTE_MARKER, NETWORK_MARKER, PHASE_MARKER)
        ):
            raise unittest.SkipTest(
                "requires Docker image with both runtime policy hooks and transfer-phase marker"
            )
        if shutil.which(run.BINARIES["congestion-aware"]) is None:
            raise unittest.SkipTest("requires ASTRA congestion-aware binary")

    def test_many_request_cli_compute_network_permutations(self):
        for compute, network in POLICY_PAIRS:
            with (
                self.subTest(compute=compute, network=network),
                tempfile.TemporaryDirectory() as temporary,
            ):
                output = Path(temporary) / "run"
                environment = dict(os.environ)
                # Invalid inherited values make successful execution prove CLI precedence.
                environment.update(
                    ASTRA_COMPUTE_POLICY="invalid-inherited-compute",
                    ASTRA_NETWORK_POLICY="invalid-inherited-network",
                    ASTRA_SCHEDULER_PATH="/missing/inherited/scheduler",
                    ASTRA_POLICY_EVENTS="/missing/inherited/events.json",
                    ASTRA_EVENT_TIMING_DIR="/missing/inherited/timing",
                )
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "astra.run",
                        *arguments(output, compute, network),
                    ],
                    cwd=ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                details = result.stdout + "\n" + result.stderr
                if (output / "summary.json").is_file():
                    details += "\n" + (output / "summary.json").read_text()
                self.assertEqual(result.returncode, 0, details)
                summary = self.assert_metadata_and_graph(output, compute, network)
                self.assertEqual(summary["backend"], "congestion-aware")
                self.assertIn(COMPUTE_MARKER, summary["astra_sim_revision"])
                self.assertIn(NETWORK_MARKER, summary["astra_sim_revision"])
                self.assertIn(PHASE_MARKER, summary["astra_sim_revision"])
                self.assertTrue((output / "gantt.png").is_file())
                self.assertTrue((output / "simulator.log").is_file())
                self.assertEqual(
                    summary["event_timing"]["raw_files"],
                    [f"event_timing.rank{rank}.log" for rank in range(8)],
                )
                for rank in range(8):
                    self.assertGreater(
                        (output / f"event_timing.rank{rank}.log").stat().st_size, 0
                    )
                    self.assertTrue((output / f"workload.{rank}.et").is_file())


if __name__ == "__main__":
    unittest.main()
