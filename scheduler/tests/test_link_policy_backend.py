"""Compile a small fixture against the container's actual patched backend sources."""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

BACKEND = Path("/opt/astra-sim/extern/network_backend/analytical")
REVISION = Path("/opt/astra-sim-revision")


@unittest.skipUnless(
    BACKEND.is_dir() and shutil.which("c++"),
    "requires the container's analytical backend sources and C++ compiler",
)
class LinkPolicyBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (
            not REVISION.is_file()
            or "analytical-python-scheduler-v1" not in REVISION.read_text()
        ):
            raise RuntimeError(
                "Rebuild with docker compose build for analytical-python-scheduler-v1"
            )
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.binary = Path(cls.temp.name) / "link-policy-test"
        sources = [
            "common/NetworkFunction.cpp",
            "common/event-queue/Event.cpp",
            "common/event-queue/EventList.cpp",
            "common/event-queue/EventQueue.cpp",
            "congestion_aware/network/Chunk.cpp",
            "congestion_aware/network/Device.cpp",
            "congestion_aware/network/Link.cpp",
        ]
        python_flags = shlex.split(
            subprocess.check_output(
                ["python3-config", "--includes", "--embed", "--ldflags"],
                text=True,
                timeout=10,
            )
        )
        result = subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                # Upstream asserts an unsigned timestamp is >= 0 in debug builds.
                "-Wno-error=type-limits",
                "-I",
                str(BACKEND / "include/astra-network-analytical"),
                str(Path(__file__).with_name("link_policy_fixture.cpp")),
                *(str(BACKEND / source) for source in sources),
                *python_flags,
                "-o",
                str(cls.binary),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def run_fixture(self, policy, *args, scheduler_path=None):
        environment = dict(os.environ)
        environment.pop("ASTRA_NETWORK_POLICY", None)
        environment["ASTRA_SCHEDULER_PATH"] = str(
            scheduler_path or Path(__file__).resolve().parents[1]
        )
        if policy is not None:
            environment["ASTRA_NETWORK_POLICY"] = policy
        return subprocess.run(
            [str(self.binary), *args],
            env=environment,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_contended_order_times_nonpreemption_and_stable_ties(self):
        expected = {
            "fifo": [(0, 1005), (1, 1105), (2, 1115), (3, 1615), (4, 1715)],
            "sjf": [(0, 1005), (2, 1015), (1, 1115), (4, 1215), (3, 1715)],
            "ljf": [(0, 1005), (3, 1505), (1, 1605), (4, 1705), (2, 1715)],
        }
        for policy, rows in expected.items():
            with self.subTest(policy=policy):
                result = self.run_fixture(policy)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    [
                        tuple(map(int, line.split()))
                        for line in result.stdout.splitlines()
                    ],
                    rows,
                )

    def test_unset_policy_matches_fifo(self):
        unset = self.run_fixture(None)
        fifo = self.run_fixture("fifo")
        self.assertEqual(unset.returncode, 0, unset.stderr)
        self.assertEqual(unset.stdout, fifo.stdout)

    def test_uncontended_timing_is_policy_independent(self):
        results = [
            self.run_fixture(policy, "isolated") for policy in ("fifo", "sjf", "ljf")
        ]
        for result in results:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, results[0].stdout)

    def test_invalid_policy_fails_instead_of_silently_using_fifo(self):
        result = self.run_fixture("typo")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown network scheduler policy", result.stderr)
        self.assertIn("no fallback policy was used", result.stderr)

    def test_backend_executes_existing_python_fifo_next(self):
        # Change only the Python implementation; the same native binary must
        # change its grants. This distinguishes the bridge from C++ replicas.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = Path(__file__).resolve().parents[1]
            for package in ("schedulers", "speculative"):
                shutil.copytree(
                    project / package,
                    root / package,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
            fifo = root / "schedulers/fifo.py"
            fifo.write_text(
                fifo.read_text().replace("self.queue.pop(0)", "self.queue.pop(-1)")
            )
            result = self.run_fixture("fifo", scheduler_path=root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                [int(line.split()[0]) for line in result.stdout.splitlines()],
                [0, 4, 3, 2, 1],
            )

    def test_python_failure_does_not_silently_use_cpp_fifo(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = Path(__file__).resolve().parents[1]
            for package in ("schedulers", "speculative"):
                shutil.copytree(
                    project / package,
                    root / package,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
            fifo = root / "schedulers/fifo.py"
            fifo.write_text(
                fifo.read_text().replace(
                    "return next", "raise RuntimeError('policy failure sentinel')"
                )
            )
            result = self.run_fixture("fifo", scheduler_path=root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("policy failure sentinel", result.stderr)
            self.assertIn("no fallback policy was used", result.stderr)
