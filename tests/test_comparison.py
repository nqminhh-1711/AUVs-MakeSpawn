"""Paired seeds, GA/DRL integration and scientifically labelled convergence."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from compare_algorithms import optimizer_seeds, plot_comparison, run_comparison, step_values
from dataset_makespan import generate_scenario, save_scenario
from scripts.run_default import build_parser, summarize


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_seed_selection_and_cli(self):
        self.assertEqual(optimizer_seeds(42, 7), [49])
        self.assertEqual(optimizer_seeds(42, 7, [7, 13, 7]), [7, 13])
        for bad in ([], [-1], [2 ** 32]):
            with self.assertRaises(ValueError):
                optimizer_seeds(42, 0, bad)
        args = build_parser().parse_args(["--models", "ga", "ndqn", "--seeds", "7", "13"])
        self.assertEqual(args.models, ["ga", "ndqn"])
        self.assertEqual(args.seeds, [7, 13])
        self.assertEqual(build_parser().parse_args([]).models, ["all"])

    def test_convergence_uses_sample_hold_and_final_duplicate(self):
        points = [{"progress": 0, "best_makespan_s": 100},
                  {"progress": 0.5, "best_makespan_s": 80},
                  {"progress": 1, "best_makespan_s": 70},
                  {"progress": 1, "best_makespan_s": 60}]
        np.testing.assert_array_equal(step_values(points, np.linspace(0, 1, 5)), [100, 100, 80, 80, 60])

    def test_all_three_algorithms_share_seeds_matrices_and_plot_actual_histories(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            for sid in (0, 7):
                scenario = generate_scenario(sid, 42 + sid, 3, 2, 50, 1.5, 0.2, space_size=100)
                save_scenario(scenario, dataset)
            (dataset / "index.json").write_text(json.dumps({"records": [{"scenario_id": 0}, {"scenario_id": 7}]}))
            rows = run_comparison(dataset, root / "training", 12, seeds=[7, 13],
                                   ga_pop_size=5, ga_generations=2,
                                   drl_ga_pop_size=3, drl_ga_generations=1,
                                   device="cpu", verbose=0, net_arch=[16, 16],
                                   n_quantiles=8, tensorboard=False)
            self.assertEqual(len(rows), 12)
            self.assertEqual({row["model"] for row in rows}, {"ga", "ndqn", "qrdqn"})
            for sid in (0, 7):
                for seed in (7, 13):
                    group = [row for row in rows if row["scenario_id"] == sid and row["seed"] == seed]
                    self.assertEqual(len(group), 3)
                    self.assertEqual({row["scenario_seed"] for row in group}, {42 + sid})
                    self.assertEqual(len({row["delay_matrix_sha256"] for row in group}), 1)
                    self.assertEqual({row["route_passes"] for row in group}, {2})
                    for row in group:
                        self.assertEqual(row["status"], "success", row)
                        with Path(row["convergence_file"]).open() as stream:
                            points = list(csv.DictReader(stream))
                        best = np.array([float(point["best_makespan_s"]) for point in points])
                        self.assertTrue(np.isfinite(best).all())
                        self.assertTrue((np.diff(best) <= 1e-9).all())
                        self.assertAlmostEqual(best[-1], row["makespan_s"])
                        self.assertEqual(float(points[0]["iteration"]), 0)
                        self.assertEqual(float(points[-1]["progress"]), 1)
                        native = np.array([float(point["iteration"]) for point in points])
                        self.assertTrue((np.diff(native) >= 0).all())
                        elapsed = np.array([float(point["elapsed_seconds"]) for point in points])
                        self.assertTrue((np.diff(elapsed) >= 0).all())
                        self.assertEqual(points[-1]["unit"], "generations" if row["model"] == "ga" else "timesteps")
            self.assertEqual(len({row["convergence_file"] for row in rows}), 12)
            schedule = json.loads((root / "training/seed_schedule.json").read_text())
            self.assertEqual([item["scenario_id"] for item in schedule], [0, 7])
            summary = summarize(rows)
            ga_summary = next(row for row in summary if row["model"] == "ga")
            self.assertIsNone(ga_summary["mean_policy_makespan_s"])
            self.assertEqual(ga_summary["n_policy_makespan_s"], 0)
            curve_summary = plot_comparison(rows, root / "plots")
            for filename in ("convergence.png", "convergence_progress.png", "comparison.png",
                             "convergence_raw.csv", "convergence_summary.csv"):
                self.assertTrue((root / "plots" / filename).exists(), filename)
            metadata = json.loads((root / "plots/plot_metadata.json").read_text())
            self.assertEqual(metadata["n_paired_runs"], 4)
            self.assertEqual(metadata["n_scenarios"], 2)
            for model in ("ga", "ndqn", "qrdqn"):
                last = [point for point in curve_summary if point["model"] == model][-1]
                expected = np.mean([row["makespan_s"] for row in rows if row["model"] == model])
                self.assertAlmostEqual(last["mean_best_makespan_s"], expected)
            # A failed GA pair must also be excluded from DRL comparison averages.
            incomplete = [dict(row) for row in rows]
            incomplete[0]["status"] = "failed"
            plot_comparison(incomplete, root / "incomplete")
            metadata = json.loads((root / "incomplete/plot_metadata.json").read_text())
            self.assertEqual(metadata["n_paired_runs"], 3)

    def test_no_common_successful_pairs_do_not_create_misleading_plots(self):
        rows = [{"config": "x", "scenario_id": 0, "seed": 7, "model": model,
                 "status": "failed" if model == "ga" else "success"}
                for model in ("ga", "ndqn")]
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(plot_comparison(rows, temp), [])
            self.assertFalse((Path(temp) / "comparison.png").exists())


if __name__ == "__main__":
    unittest.main()
