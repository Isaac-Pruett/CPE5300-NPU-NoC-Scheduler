"""All-policy batches preserve inputs, discover policies, and fail safely."""

import io
import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from astra.run import BINARIES
from experiments.compare_schedulers import main, run_experiment
from schedulers.discovery import discover_schedulers


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "batch with spaces"
        self.commands = []

    def simulate(self, command, **kwargs):
        self.commands.append(command)
        policy = command[command.index("--policy") + 1]
        workload = command[command.index("--workload") + 1]
        output = Path(command[command.index("--output-dir") + 1])
        snapshot = Path(command[command.index("--config-dir") + 1])
        output.mkdir()
        for path in snapshot.iterdir():
            shutil.copyfile(path, output / path.name)
        summary = {
            "status": "completed",
            "workload": workload,
            "backend": command[command.index("--backend") + 1],
            "timing_source": "synthetic",
            "astra_sim_revision": "test-revision",
            "scheduling_policy": policy,
            "network_policy": command[command.index("--network-policy") + 1],
            "compute_scheduler_implementation": "native"
            if policy == "none"
            else "astra_ready_queue",
            "network_scheduler_implementation": (
                "python"
                if command[command.index("--network-policy") + 1] != "fifo"
                else "native"
            ),
            "parameters": {"compute_schedule": {"0": [0]}, "scheduling_policy": policy},
            "ranks": {"0": {"cycles": 100}},
        }
        (output / "summary.json").write_text(json.dumps(summary))
        (output / "events.json").write_text(
            json.dumps(
                {
                    "num_ranks": 1,
                    "parameters": {
                        "scheduling_policy": policy,
                        "compute_scheduling_mode": "native"
                        if policy == "none"
                        else "runtime",
                    },
                    "events": [{"event_id": 0, "name": "job"}],
                }
            )
        )
        return subprocess.CompletedProcess(command, 0)

    def test_all_discovered_policies_share_inputs_and_fifo_is_baseline(self):
        discovered = {
            "sjf": object,
            "new-policy": object,
            "fifo": object,
            "ljf": object,
        }
        with (
            patch(
                "experiments.compare_schedulers.discover_schedulers",
                return_value=discovered,
            ) as discover,
            patch(
                "experiments.compare_schedulers.subprocess.run",
                side_effect=self.simulate,
            ),
            patch("experiments.compare_schedulers.save_chart") as chart,
            patch("experiments.compare_schedulers.save_gantt") as gantt,
            redirect_stdout(io.StringIO()),
        ):
            result = run_experiment(
                output_dir=self.output, runner_args=["--decode-tokens", "8"]
            )
        self.assertEqual(result, self.output)
        manifest = json.loads((result / "batch.json").read_text())
        compute = ["fifo", "ljf", "new-policy", "sjf"]
        expected = [f"compute-{name}__network-fifo" for name in compute]
        discover.assert_called_once_with()
        self.assertNotIn("comparison_axis", manifest)
        self.assertEqual(manifest["experiment"], "h100")
        self.assertEqual(manifest["workload"], "policy-demo")
        self.assertEqual(manifest["policies"], expected)
        self.assertEqual(manifest["completed_policies"], expected)
        self.assertEqual(manifest["status"], "completed")
        snapshots = set()
        self.assertEqual(len(self.commands), len(expected))
        for name, command in zip(compute, self.commands):
            self.assertEqual(command[command.index("--policy") + 1], name)
            self.assertEqual(command[command.index("--workload") + 1], "policy-demo")
            snapshots.add(command[command.index("--config-dir") + 1])
            self.assertEqual(command[-2:], ["--decode-tokens", "8"])
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(Path(snapshots.pop()).name, "h100_sxm_pair")
        chart.assert_called_once()
        self.assertEqual(
            [run.summary["scheduling_policy"] for run in chart.call_args.args[0]],
            compute,
        )
        for run in chart.call_args.args[0]:
            saved = json.loads((run.directory / "summary.json").read_text())
            self.assertNotIn("comparison_axis", saved)
        self.assertEqual(manifest["comparison_warnings"], [])
        self.assertEqual(chart.call_args.args[1], result / "comparison.png")
        gantt.assert_called_once_with(
            [result / name for name in expected], result / "gantt.png"
        )

    def test_real_discovery_runs_every_compute_scheduler(self):
        policies = discover_schedulers()
        self.assertIn("fifo", policies)
        self.assertIn("sjf", policies)
        with (
            patch(
                "experiments.compare_schedulers.discover_schedulers",
                wraps=discover_schedulers,
            ) as discover,
            patch(
                "experiments.compare_schedulers.subprocess.run",
                side_effect=self.simulate,
            ),
            patch("experiments.compare_schedulers.save_chart"),
            patch("experiments.compare_schedulers.save_gantt"),
            redirect_stdout(io.StringIO()),
        ):
            run_experiment(output_dir=self.output)
        discover.assert_called_once_with()
        self.assertEqual(
            {command[command.index("--policy") + 1] for command in self.commands},
            set(policies),
        )

    def test_presets_compare_compute_policies(self):
        for experiment, workload, config in (("h100", "policy-demo", "h100_sxm_pair"),):
            with (
                self.subTest(experiment=experiment),
                patch(
                    "experiments.compare_schedulers.discover_schedulers",
                    return_value={"fifo": object, "sjf": object},
                ),
                patch(
                    "experiments.compare_schedulers.subprocess.run",
                    side_effect=self.simulate,
                ),
                patch("experiments.compare_schedulers.save_chart"),
                patch("experiments.compare_schedulers.save_gantt"),
                redirect_stdout(io.StringIO()),
            ):
                self.commands.clear()
                output = run_experiment(experiment, output_dir=self.output / experiment)
                for policy, command in zip(("fifo", "sjf"), self.commands):
                    self.assertEqual(command[command.index("--workload") + 1], workload)
                    self.assertEqual(command[command.index("--policy") + 1], policy)
                    self.assertEqual(
                        Path(command[command.index("--config-dir") + 1]).name, config
                    )
                self.assertEqual(len(self.commands), 2)
                self.assertEqual(
                    json.loads((output / "batch.json").read_text())[
                        "comparison_warnings"
                    ],
                    [],
                )

    def test_invalid_backend_is_rejected_before_output_or_children(self):
        with (
            patch("experiments.compare_schedulers.subprocess.run") as child,
            self.assertRaisesRegex(ValueError, "congestion-aware"),
        ):
            run_experiment(
                output_dir=self.output,
                backend="congestion-unaware",
                network_policies=["sjf"],
            )
        child.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_mismatched_child_compute_policy_metadata_is_rejected(self):
        for field, value in (("scheduling_policy", "sjf"),):
            with self.subTest(field=field):
                output = self.output / field

                def mismatched(command, **kwargs):
                    result = self.simulate(command, **kwargs)
                    path = (
                        Path(command[command.index("--output-dir") + 1])
                        / "summary.json"
                    )
                    summary = json.loads(path.read_text())
                    summary[field] = value
                    path.write_text(json.dumps(summary))
                    return result

                with (
                    patch(
                        "experiments.compare_schedulers.discover_schedulers",
                        return_value={"fifo": object},
                    ),
                    patch(
                        "experiments.compare_schedulers.subprocess.run",
                        side_effect=mismatched,
                    ),
                    patch("experiments.compare_schedulers.save_chart") as chart,
                    patch("experiments.compare_schedulers.save_gantt") as gantt,
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(ValueError),
                ):
                    run_experiment(output_dir=output)
                chart.assert_not_called()
                gantt.assert_not_called()
                manifest = json.loads((output / "batch.json").read_text())
                self.assertEqual(manifest["status"], "failed")
                self.assertEqual(manifest["completed_policies"], [])
                summary = json.loads(
                    (output / "compute-fifo__network-fifo" / "summary.json").read_text()
                )
                self.assertNotIn("comparison_axis", summary)

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("existing data")
        with patch("experiments.compare_schedulers.subprocess.run") as child:
            with self.assertRaises(FileExistsError):
                run_experiment(output_dir=self.output)
        child.assert_not_called()
        self.assertEqual(sentinel.read_text(), "existing data")

    def test_failed_policy_stops_batch_without_partial_chart(self):
        def fail_second(command, **kwargs):
            if self.commands:
                self.commands.append(command)
                return subprocess.CompletedProcess(command, 1)
            return self.simulate(command, **kwargs)

        with (
            patch(
                "experiments.compare_schedulers.discover_schedulers",
                return_value={"fifo": object, "bad": object, "later": object},
            ),
            patch(
                "experiments.compare_schedulers.subprocess.run", side_effect=fail_second
            ),
            patch("experiments.compare_schedulers.save_chart") as chart,
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "bad.*failed"),
        ):
            run_experiment(output_dir=self.output)
        manifest = json.loads((self.output / "batch.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["completed_policies"], ["compute-fifo__network-fifo"])
        self.assertEqual(len(self.commands), 2)
        chart.assert_not_called()

    def test_incomplete_zero_exit_run_is_not_compared(self):
        def incomplete(command, **kwargs):
            result = self.simulate(command, **kwargs)
            output = Path(command[command.index("--output-dir") + 1])
            path = output / "summary.json"
            summary = json.loads(path.read_text())
            summary["status"] = "running"
            path.write_text(json.dumps(summary))
            return result

        with (
            patch(
                "experiments.compare_schedulers.subprocess.run", side_effect=incomplete
            ),
            patch("experiments.compare_schedulers.save_chart") as chart,
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "not completed"),
        ):
            run_experiment(output_dir=self.output)
        chart.assert_not_called()
        self.assertEqual(len(self.commands), 1)
        summary = json.loads(
            (self.output / "compute-fifo__network-fifo" / "summary.json").read_text()
        )
        self.assertNotIn("comparison_axis", summary)

    def test_forwarding_cannot_override_managed_options_or_abbreviations(self):
        for option in (
            "--policy=sjf",
            "--pol",
            "--network-policy=sjf",
            "--network-pol",
            "--output-dir",
            "--config-dir=x",
            "--list-policies",
            "--workload",
            "--backend",
            "--timeout",
        ):
            with (
                self.subTest(option=option),
                self.assertRaisesRegex(ValueError, "managed"),
            ):
                run_experiment(output_dir=self.output, runner_args=[option])
        self.assertFalse(self.output.exists())

    def test_empty_discovery_and_invalid_timeout_do_not_create_outputs(self):
        with patch(
            "experiments.compare_schedulers.discover_schedulers", return_value={}
        ):
            with self.assertRaisesRegex(ValueError, "no schedulers"):
                run_experiment(output_dir=self.output)
        for timeout in (0, -1, float("nan"), float("inf")):
            with (
                self.subTest(timeout=timeout),
                self.assertRaisesRegex(ValueError, "timeout"),
            ):
                run_experiment(output_dir=self.output, timeout=timeout)
        self.assertFalse(self.output.exists())

    def test_cartesian_matrix_has_distinct_pair_names_and_manifest(self):
        with (
            patch(
                "experiments.compare_schedulers.subprocess.run",
                side_effect=self.simulate,
            ),
            patch("experiments.compare_schedulers.save_chart") as chart,
            patch("experiments.compare_schedulers.save_gantt"),
            redirect_stdout(io.StringIO()),
        ):
            run_experiment(
                output_dir=self.output,
                workload="prefill-decode-many",
                config_dir="generic_8rank",
                compute_policies=["none", "fifo", "sjf", "fifo"],
                network_policies=["fifo", "sjf", "fifo"],
                runner_args=["--requests-num", "7"],
            )
        manifest = json.loads((self.output / "batch.json").read_text())
        expected_pairs = [
            (c, n) for c in ("none", "fifo", "sjf") for n in ("fifo", "sjf")
        ]
        self.assertEqual(len(self.commands), 6)
        self.assertEqual(manifest["compute_policies"], ["none", "fifo", "sjf"])
        self.assertEqual(manifest["network_policies"], ["fifo", "sjf"])
        self.assertEqual(manifest["completed_policies"], manifest["policies"])
        self.assertEqual(len(set(manifest["runs"].values())), 6)
        self.assertEqual(len({run.label for run in chart.call_args.args[0]}), 6)
        for command, (compute, network), entry in zip(
            self.commands, expected_pairs, manifest["policy_pairs"]
        ):
            label = f"compute-{compute}__network-{network}"
            self.assertEqual(
                entry,
                {
                    "label": label,
                    "scheduling_policy": compute,
                    "network_policy": network,
                },
            )
            self.assertEqual(manifest["runs"][label], str(self.output / label))
            self.assertEqual(
                manifest["run_metadata"][label],
                {
                    "scheduling_policy": compute,
                    "network_policy": network,
                    "compute_scheduler_implementation": "native"
                    if compute == "none"
                    else "astra_ready_queue",
                    "network_scheduler_implementation": "native"
                    if network == "fifo"
                    else "python",
                    "compute_scheduling_mode": "native"
                    if compute == "none"
                    else "runtime",
                },
            )
            self.assertEqual(command[command.index("--policy") + 1], compute)
            self.assertEqual(command[command.index("--network-policy") + 1], network)
            self.assertEqual(
                command[command.index("--workload") + 1], "prefill-decode-many"
            )
            self.assertEqual(command[-2:], ["--requests-num", "7"])
            self.assertEqual(
                Path(command[command.index("--config-dir") + 1]).name, "generic_8rank"
            )
        self.assertEqual(manifest["comparison_warnings"], [])

    def test_invalid_axis_selection_fails_before_output(self):
        for kwargs in (
            {"compute_policies": ["unknown"]},
            {"network_policies": ["none"]},
            {"network_policies": ["unknown"]},
            {"compute_policies": []},
            {"network_policies": []},
        ):
            with (
                self.subTest(kwargs=kwargs),
                patch("experiments.compare_schedulers.subprocess.run") as child,
            ):
                with self.assertRaises(ValueError):
                    run_experiment(output_dir=self.output, **kwargs)
                child.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_congestion_unaware_allows_native_fifo_network(self):
        with (
            patch(
                "experiments.compare_schedulers.subprocess.run",
                side_effect=self.simulate,
            ),
            patch("experiments.compare_schedulers.save_chart"),
            patch("experiments.compare_schedulers.save_gantt"),
            redirect_stdout(io.StringIO()),
        ):
            run_experiment(
                output_dir=self.output,
                backend="congestion-unaware",
                compute_policies=["none"],
            )
        self.assertEqual(len(self.commands), 1)
        self.assertIn("congestion-unaware", self.commands[0])

    def test_mismatched_child_network_policy_is_rejected(self):
        def mismatched(command, **kwargs):
            result = self.simulate(command, **kwargs)
            path = Path(command[command.index("--output-dir") + 1]) / "summary.json"
            summary = json.loads(path.read_text())
            summary["network_policy"] = "sjf"
            path.write_text(json.dumps(summary))
            return result

        with (
            patch(
                "experiments.compare_schedulers.subprocess.run", side_effect=mismatched
            ),
            patch("experiments.compare_schedulers.save_chart") as chart,
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "network scheduler"),
        ):
            run_experiment(output_dir=self.output, compute_policies=["fifo"])
        chart.assert_not_called()
        self.assertEqual(
            json.loads((self.output / "batch.json").read_text())["status"], "failed"
        )

    def test_cli_matrix_many_requests(self):
        with (
            patch(
                "sys.argv",
                [
                    "compare_schedulers",
                    "--workload",
                    "prefill-decode-many",
                    "--compute-policies",
                    "none",
                    "sjf",
                    "--network-policies",
                    "fifo",
                    "sjf",
                    "--",
                    "--requests-num",
                    "7",
                ],
            ),
            patch("experiments.compare_schedulers.run_experiment") as experiment,
        ):
            main()
        kwargs = experiment.call_args.kwargs
        self.assertEqual(kwargs["compute_policies"], ["none", "sjf"])
        self.assertEqual(kwargs["network_policies"], ["fifo", "sjf"])
        self.assertEqual(kwargs["workload"], "prefill-decode-many")
        self.assertEqual(kwargs["runner_args"], ["--requests-num", "7"])
        self.assertIsNone(kwargs["config_dir"])  # h100 preset remains the default.

    def test_cli_defaults_to_h100(self):
        with (
            patch("sys.argv", ["compare_schedulers"]),
            patch("experiments.compare_schedulers.run_experiment") as experiment,
        ):
            main()
        self.assertEqual(experiment.call_args.args, ("h100",))
        self.assertIsNone(experiment.call_args.kwargs["workload"])
        self.assertIsNone(experiment.call_args.kwargs["config_dir"])

    def test_cli_overrides_and_forwarding(self):
        with (
            patch(
                "sys.argv",
                [
                    "compare_schedulers",
                    "--experiment",
                    "h100",
                    "--workload",
                    "prefill-decode",
                    "--config-dir",
                    "h100_sxm_pair",
                    "--backend",
                    "congestion-aware",
                    "--",
                    "--decode-tokens",
                    "8",
                ],
            ),
            patch("experiments.compare_schedulers.run_experiment") as experiment,
        ):
            main()
        self.assertEqual(experiment.call_args.args, ("h100",))
        self.assertEqual(experiment.call_args.kwargs["workload"], "prefill-decode")
        self.assertEqual(experiment.call_args.kwargs["backend"], "congestion-aware")
        self.assertEqual(
            experiment.call_args.kwargs["runner_args"], ["--decode-tokens", "8"]
        )


class BatchSimulationTests(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which(BINARIES["congestion-aware"]), "requires container ASTRA binary"
    )
    def test_h100_experiment_completes_and_generates_png(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("h100",):
                with self.subTest(experiment=name), redirect_stdout(io.StringIO()):
                    output = run_experiment(
                        name, output_dir=Path(directory) / name, timeout=30
                    )
                    manifest = json.loads((output / "batch.json").read_text())
                    self.assertEqual(manifest["status"], "completed")
                    self.assertNotIn("comparison_axis", manifest)
                    self.assertEqual(
                        set(manifest["compute_policies"]), set(discover_schedulers())
                    )
                    self.assertEqual(
                        manifest["completed_policies"], manifest["policies"]
                    )
                    self.assertEqual(
                        manifest["policies"][0], "compute-fifo__network-fifo"
                    )
                    self.assertEqual(manifest["comparison_warnings"], [])
                    self.assertTrue(
                        (output / "comparison.png")
                        .read_bytes()
                        .startswith(b"\x89PNG\r\n\x1a\n")
                    )
                    self.assertTrue(
                        (output / "gantt.png")
                        .read_bytes()
                        .startswith(b"\x89PNG\r\n\x1a\n")
                    )
                    for policy in manifest["policies"]:
                        summary = json.loads(
                            (output / policy / "summary.json").read_text()
                        )
                        self.assertEqual(summary["status"], "completed")
                        self.assertNotIn("comparison_axis", summary)
                        self.assertEqual(
                            summary["scheduling_policy"],
                            policy.removeprefix("compute-").removesuffix(
                                "__network-fifo"
                            ),
                        )


if __name__ == "__main__":
    unittest.main()
