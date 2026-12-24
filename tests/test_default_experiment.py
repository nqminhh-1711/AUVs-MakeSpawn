"""Default experiment controls, fixed physical boundaries and averaged outputs."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from auv_astar_edge_delay import Grid, UnderwaterEnvironment, compute_grid_transition_delay
from dataset_makespan import generate_scenario, load_scenario, save_scenario
from generate_dataset import SPACE_SIZE_M
from generate_massive_dataset import SPACE_SIZE_M as MASSIVE_SPACE_SIZE_M
from scripts.run_default import build_parser, run_default, summarize


class DefaultExperimentTests(unittest.TestCase):
    def test_default_table_and_allowed_controls(self):
        parser = build_parser()
        args = parser.parse_args([])
        self.assertEqual((args.n_nodes, args.n_auvs, args.grid_size), (20, 4, 100))
        self.assertEqual((args.auv_speed, args.current_max, args.comm_radius, args.repeats),
                         (1.0, 0.8, 100, 30))
        self.assertEqual(SPACE_SIZE_M, 1000)
        self.assertEqual(MASSIVE_SPACE_SIZE_M, 1000)
        for fleet in range(2, 6):
            changed = parser.parse_args(["--n-auvs", str(fleet), "--grid-size", "300"])
            self.assertEqual(changed.n_auvs, fleet)
            self.assertEqual(changed.grid_size, 300)
        self.assertEqual(parser.parse_args(["--grid-size", "80"]).grid_size, 80)
        expanded = parser.parse_args(["--n-nodes", "60", "--n-auvs", "7"])
        self.assertEqual((expanded.n_nodes, expanded.n_auvs), (60, 7))
        for options in (["--grid-size", "79"], ["--n-auvs", "0"], ["--grid-size", "301"],
                        ["--grid-size", "nan"], ["--repeats", "0"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(options)

    def test_300m_cells_preserve_1000m_boundary_and_real_distances(self):
        env = UnderwaterEnvironment(4, 4, 4, 300, current_field=np.zeros((4, 4, 4, 3)),
                                    space_size=1000)
        np.testing.assert_array_equal(env.cell_center(Grid(3, 3, 3)), [950, 950, 950])
        delay = compute_grid_transition_delay(env, Grid(2, 0, 0), Grid(3, 0, 0), 1.0)
        self.assertAlmostEqual(delay, 200, places=5)
        # The full cell contributes 150 m and the short cell 50 m, not 100+100.
        env.current[2, 0, 0, 0] = 0.5
        with_current = compute_grid_transition_delay(env, Grid(2, 0, 0), Grid(3, 0, 0), 1.0)
        against_current = compute_grid_transition_delay(env, Grid(3, 0, 0), Grid(2, 0, 0), 1.0)
        self.assertAlmostEqual(with_current, 150 / 1.5 + 50, places=5)
        self.assertAlmostEqual(against_current, 50 + 150 / 0.5, places=5)
        scenario = generate_scenario(0, 42, 4, 2, 300, 1, 0.8)
        self.assertEqual(scenario.metadata["grid_dims"], [4, 4, 4])
        self.assertEqual(scenario.metadata["space_size_m"], 1000)
        with tempfile.TemporaryDirectory() as temp:
            loaded = load_scenario(save_scenario(scenario, temp))
            self.assertEqual(loaded.env.space_size, 1000)
            np.testing.assert_array_equal(loaded.env.cell_center(Grid(3, 3, 3)), [950] * 3)
            np.testing.assert_array_equal(scenario.delay_matrix, loaded.delay_matrix)

    def test_averages_record_failures_and_keep_metrics_separate(self):
        rows = [{"model": "ndqn", "status": "success", "makespan_s": 10,
                 "policy_makespan_s": 16, "ga_makespan_s": 20},
                {"model": "ndqn", "status": "success", "makespan_s": 14,
                 "policy_makespan_s": 20, "ga_makespan_s": 20},
                {"model": "ndqn", "status": "failed", "error": "example"}]
        result = summarize(rows)[0]
        self.assertEqual((result["n_runs"], result["n_success"], result["n_failed"]), (3, 2, 1))
        self.assertEqual(result["mean_makespan_s"], 12)
        self.assertEqual(result["std_makespan_s"], 2)
        self.assertEqual(result["mean_policy_makespan_s"], 18)

    def test_default_runner_generates_trains_and_summarizes(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            args = build_parser().parse_args([
                "--n-nodes", "4", "--n-auvs", "2", "--grid-size", "300",
                "--repeats", "1", "--timesteps", "12", "--models", "ndqn",
                "--device", "cpu", "--output", temp])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_default(args), 0)
            folder = Path(temp)
            config = json.loads((folder / "default_experiment_config.json").read_text())
            self.assertEqual(config["space_size_m"], 1000)
            metadata = json.loads((folder / "dataset/scenario_0000/metadata.json").read_text())
            self.assertEqual((metadata["n_nodes"], metadata["n_auvs"], metadata["grid_size_m"]), (4, 2, 300))
            self.assertEqual((metadata["auv_speed_ms"], metadata["current_max_ms"]), (1, 0.8))
            summary = json.loads((folder / "summary.json").read_text())[0]
            self.assertEqual(summary["n_success"], 1)
            self.assertTrue((folder / "summary.csv").exists())
            self.assertTrue((folder / "training/makespan_results.csv").exists())


if __name__ == "__main__":
    unittest.main()
