"""Verify general ASTRA comparison reports and completion-cycle charts."""

import io
import itertools
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from compare_results import comparison_warnings, load_run, print_report, save_chart


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_run(self, name, cycles=100, policy="fifo"):
        directory = self.root / name
        directory.mkdir()
        summary = {
            "status": "completed",
            "workload": "example",
            "backend": "congestion-aware",
            "timing_source": "synthetic",
            "astra_sim_revision": "revision",
            "scheduling_policy": policy,
            "parameters": {
                "size": 10,
                "scheduling_policy": policy,
                "compute_schedule": {"0": [0], "1": [1]},
            },
            "ranks": {"0": {"cycles": cycles}, "1": {"cycles": cycles // 2}},
        }
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "events.json").write_text(
            json.dumps(
                {
                    "num_ranks": 2,
                    "events": [
                        {"event_id": 0, "name": "first"},
                        {"event_id": 1, "name": "second"},
                    ],
                }
            )
        )
        for name in ("system.json", "network.yml", "remote_memory.json"):
            (directory / name).write_text("same configuration")
        return directory

    def test_completion_is_max_not_sum_and_policy_metadata_is_ignored(self):
        baseline = load_run(self.make_run("fifo", 100))
        candidate = load_run(self.make_run("sjf", 50, "sjf") / "summary.json")
        self.assertEqual(baseline.completion_cycles, 100)
        self.assertEqual(comparison_warnings([baseline, candidate]), [])
        output = io.StringIO()
        with redirect_stdout(output):
            print_report([baseline, candidate], [])
        self.assertIn("2.000x", output.getvalue())
        self.assertIn("0:first", output.getvalue())
        self.assertIn("N/A", output.getvalue())  # Missing optional compute metrics.

    def test_run_label_uses_compute_policy(self):
        run = load_run(self.make_run("candidate", policy="sjf"))
        self.assertEqual(run.label, "candidate (compute=sjf, network=fifo)")
        run.summary.pop("scheduling_policy")
        self.assertEqual(run.label, "candidate (compute=unknown, network=fifo)")

    def test_runtime_policy_axes_and_implementations_do_not_suppress_ratios(self):
        baseline = load_run(self.make_run("baseline", policy="none"))
        candidate = load_run(self.make_run("candidate", 50, "sjf"))
        for run, network, mode, compute_impl, network_impl in (
            (baseline, "fifo", "native", "native", "native"),
            (candidate, "sjf", "runtime", "astra_ready_queue", "python"),
        ):
            metadata = {
                "scheduling_policy": run.summary["scheduling_policy"],
                "network_policy": network,
                "compute_scheduling_mode": mode,
                "compute_scheduler_implementation": compute_impl,
                "network_scheduler_implementation": network_impl,
            }
            run.summary.update(metadata)
            run.summary["parameters"].update(metadata)
            run.events["parameters"] = {**metadata, "requests_num": 7}
        warnings = comparison_warnings([baseline, candidate])
        self.assertEqual(warnings, [])
        self.assertIn("compute=sjf, network=sjf", candidate.label)
        output = io.StringIO()
        with redirect_stdout(output):
            print_report([baseline, candidate], warnings)
        self.assertIn("2.000x", output.getvalue())
        candidate.events["parameters"]["requests_num"] = 8
        self.assertTrue(comparison_warnings([baseline, candidate]))

    def test_unknown_policy_like_parameter_is_not_ignored(self):
        baseline = load_run(self.make_run("baseline"))
        candidate = load_run(self.make_run("candidate"))
        candidate.summary["parameters"]["policy_workload_size"] = 123
        self.assertTrue(comparison_warnings([baseline, candidate]))

    def test_compute_schedule_differences_are_expected(self):
        baseline = load_run(self.make_run("fifo"))
        candidate = load_run(self.make_run("sjf", 50, "sjf"))
        candidate.summary["parameters"]["compute_schedule"] = {"0": [1, 0]}
        self.assertEqual(comparison_warnings([baseline, candidate]), [])

    def test_runtime_and_native_runs_omit_offline_order_section(self):
        runs = [
            load_run(self.make_run("runtime")),
            load_run(self.make_run("native", policy="none")),
        ]
        runs[0].summary["parameters"].pop("compute_schedule")
        runs[1].summary["parameters"]["compute_schedule"] = {}
        output = io.StringIO()
        with redirect_stdout(output):
            print_report(runs, [])
        report = output.getvalue()
        self.assertNotIn("Offline compute orders", report)
        self.assertNotIn("No recorded compute schedule", report)
        self.assertIn("Per-rank simulated timing", report)
        self.assertIn("1.000x", report)
        self.assertIn("Exposed communication includes dependency waits", report)

    def test_mixed_runs_show_only_archived_offline_orders(self):
        archived = load_run(self.make_run("archived"))
        runtime = load_run(self.make_run("runtime"))
        runtime.summary["parameters"].pop("compute_schedule")
        output = io.StringIO()
        with redirect_stdout(output):
            print_report([runtime, archived], [])
        report = output.getvalue()
        self.assertEqual(report.count("Offline compute orders"), 1)
        offline_section = report.split("Offline compute orders", 1)[1]
        self.assertIn(archived.label, offline_section)
        self.assertIn("0:first", offline_section)
        self.assertNotIn(runtime.label, offline_section)
        self.assertNotIn("No recorded compute schedule", report)

    def test_long_compute_orders_are_previewed_without_modifying_saved_order(self):
        run = load_run(self.make_run("long"))
        run.summary["parameters"]["compute_schedule"] = {"0": list(range(100))}
        run.events["events"] = [
            {"event_id": index, "name": f"job_{index}"} for index in range(100)
        ]
        output = io.StringIO()
        with redirect_stdout(output):
            print_report([run], [])
        self.assertIn("0:job_0", output.getvalue())
        self.assertIn("75 more", output.getvalue())
        self.assertNotIn("99:job_99", output.getvalue())
        self.assertEqual(len(run.summary["parameters"]["compute_schedule"]["0"]), 100)

    def test_report_preserves_per_rank_compute_and_network_timing(self):
        run = load_run(self.make_run("timing"))
        run.summary["ranks"]["0"].update(
            compute_cycles=60, exposed_communication_cycles=40
        )
        (run.directory / "summary.json").write_text(json.dumps(run.summary))
        run = load_run(run.directory)
        output = io.StringIO()
        with redirect_stdout(output):
            print_report([run], [])
        report = output.getvalue()
        self.assertIn("Per-rank simulated timing (cycles)", report)
        self.assertIn("Exposed communication", report)
        self.assertIn("includes dependency waits; it is not link utilization", report)
        rows = [
            [cell.strip() for cell in line.split("|")]
            for line in report.splitlines()
            if run.label in line and "|" in line
        ]
        self.assertIn([run.label, "0", "100", "60", "40"], rows)
        self.assertIn([run.label, "1", "50", "N/A", "N/A"], rows)

    def test_legacy_demo_metrics_do_not_change_report(self):
        runs = [
            load_run(self.make_run("baseline")),
            load_run(self.make_run("candidate")),
        ]
        for warnings in ([], ["confounder"]):
            output = io.StringIO()
            with redirect_stdout(output):
                print_report(runs, warnings)
            expected = output.getvalue()
            self.assertIn("All runs have identical completion cycles", expected)
            if warnings:
                self.assertIn("WARNING: confounder", expected)
                self.assertNotIn("1.000x", expected)
            else:
                self.assertIn("1.000x", expected)
            for key in (
                "single_processor_metrics",
                "simulated_single_processor_metrics",
            ):
                with self.subTest(key=key, warnings=warnings):
                    for run in runs:
                        # Opaque legacy data must not be interpreted by the report.
                        run.summary[key] = {"unused_demo_metric": 123}
                        (run.directory / "summary.json").write_text(
                            json.dumps(run.summary)
                        )
                    loaded = [load_run(run.directory) for run in runs]
                    self.assertEqual(comparison_warnings(loaded), [])
                    output = io.StringIO()
                    with redirect_stdout(output):
                        print_report(loaded, warnings)
                    self.assertEqual(output.getvalue(), expected)

    def test_chart_only_plots_completion_cycles(self):
        keys = ("single_processor_metrics", "simulated_single_processor_metrics")
        states = ((), keys[:1], keys[1:], keys)
        for index, (left, right, warned) in enumerate(
            itertools.product(states, states, (False, True))
        ):
            with self.subTest(left=left, right=right, warned=warned):
                runs = [
                    load_run(self.make_run(f"chart-{index}-{rank}", cycles))
                    for rank, cycles in enumerate((100, 50))
                ]
                for run, metrics_keys in zip(runs, (left, right)):
                    for key in metrics_keys:
                        run.summary[key] = {"unused_demo_metric": 123}
                matplotlib = MagicMock()
                pyplot = matplotlib.pyplot
                figure, axis = MagicMock(), MagicMock()
                pyplot.subplots.return_value = figure, axis
                output = self.root / "plots" / "comparison.png"
                with patch.dict(
                    "sys.modules",
                    {"matplotlib": matplotlib, "matplotlib.pyplot": pyplot},
                ):
                    save_chart(runs, output, ["confounder"] if warned else [])
                matplotlib.use.assert_called_once_with("Agg")
                pyplot.subplots.assert_called_once_with(figsize=(7, 5))
                axis.bar.assert_called_once_with([0, 1], [100, 50])
                axis.set_xticks.assert_called_once_with(
                    [0, 1], [run.label for run in runs], rotation=15, ha="right"
                )
                axis.set_ylabel.assert_called_once_with(
                    "Simulated completion cycles (max across ranks)"
                )
                axis.set_title.assert_called_once_with("ASTRA-sim policy comparison")
                axis.bar_label.assert_called_once_with(
                    axis.bar.return_value, labels=["100", "50"], padding=3
                )
                if warned:
                    self.assertIn(
                        "not verified comparable", figure.text.call_args.args[2]
                    )
                else:
                    figure.text.assert_not_called()
                figure.tight_layout.assert_called_once_with(rect=(0, 0.05, 1, 1))
                self.assertTrue(output.parent.is_dir())
                figure.savefig.assert_called_once_with(output, dpi=180)
                pyplot.close.assert_called_once_with(figure)

    def test_incomplete_and_missing_rank_runs_are_rejected(self):
        for change in (
            lambda summary: summary.update(status="failed"),
            lambda summary: summary["ranks"].pop("1"),
            lambda summary: summary["ranks"]["0"].update(cycles=-1),
        ):
            directory = self.make_run(str(len(list(self.root.iterdir()))))
            path = directory / "summary.json"
            summary = json.loads(path.read_text())
            change(summary)
            path.write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                load_run(directory)

    def test_mismatched_parameters_and_configurations_suppress_speedup(self):
        baseline = load_run(self.make_run("fifo"))
        candidate = load_run(self.make_run("sjf", 50, "sjf"))
        candidate.summary["parameters"]["size"] = 20
        (candidate.directory / "network.yml").write_text("different")
        warnings = comparison_warnings([baseline, candidate])
        self.assertTrue(any("parameters" in warning for warning in warnings))
        self.assertTrue(any("network.yml" in warning for warning in warnings))
        output = io.StringIO()
        with redirect_stdout(output):
            print_report([baseline, candidate], warnings)
        self.assertNotIn("2.000x", output.getvalue())

    def test_missing_config_is_flagged_and_no_schedule_is_not_invented(self):
        run = load_run(self.make_run("none", policy="none"))
        (run.directory / "system.json").unlink()
        run.summary["parameters"].pop("compute_schedule")
        warnings = comparison_warnings([run])
        self.assertTrue(any("Missing system.json" in warning for warning in warnings))
        output = io.StringIO()
        with redirect_stdout(output):
            print_report([run], warnings)
        self.assertNotIn("Offline compute orders", output.getvalue())
        self.assertNotIn("No recorded compute schedule", output.getvalue())


if __name__ == "__main__":
    unittest.main()
