"""Small real-learning integrations: dataset discovery, CSV and all six figures."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from dataset_makespan import generate_scenario, save_scenario
from scripts.run_experiment import CFG, SWEEPS, run_figure
from train_model import run_training


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_training_reads_record_ids_and_exports_makespan(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            scenario = generate_scenario(7, 8, 3, 2, 50, 1.5, 0, space_size=100)
            save_scenario(scenario, dataset)
            (dataset / "index.json").write_text(json.dumps({"records": [{"scenario_id": 7}]}))
            rows = run_training(dataset, root / "results", 12, device="cpu", verbose=0,
                                ga_pop_size=3, ga_generations=0, net_arch=[16, 16],
                                n_quantiles=8, tensorboard=False)
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["status"], "success", row)
                self.assertEqual(row["scenario_id"], 7)
                self.assertEqual(row["n_nodes"], 3)
                self.assertEqual(row["seed"], 49)
                self.assertLessEqual(row["makespan_s"], row["ga_makespan_s"])
            self.assertEqual(rows[0]["ga_makespan_s"], rows[1]["ga_makespan_s"])
            with (root / "results/makespan_results.csv").open() as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(len(table), 2)
            self.assertNotIn("energy", table[0])

    def test_all_figures_with_actual_learning_and_small_parameter_sweeps(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = {**CFG, "n_nodes": 3, "n_auvs": 2, "grid_size": 500,
                   "n_repeats": 1, "total_steps": 12, "ga_pop": 3,
                   "ga_gen": 0, "device": "cpu"}
            small = {"fig3": ("n_nodes", [3]), "fig4": ("current", ["with", "without"]),
                     "fig5": ("convergence", [0]), "fig6": ("n_auvs", [2]),
                     "fig8": ("auv_speed", [1., 1.5]), "fig9": ("comm_radius", [100., 200.])}
            with patch.dict(SWEEPS, small), contextlib.redirect_stdout(io.StringIO()):
                for figure in small:
                    rows = run_figure(figure, cfg, temp)
                    folder = Path(temp) / figure
                    self.assertTrue((folder / f"{figure}.png").exists())
                    self.assertTrue((folder / "results.csv").exists())
                    self.assertEqual({row["model"] for row in rows}, {"ndqn", "qrdqn"})
                    for row in rows:
                        self.assertLessEqual(row["makespan_s"], row["ga_makespan_s"] + 1e-9)
                    if figure == "fig9":
                        for model in ("ndqn", "qrdqn"):
                            values = [r["makespan_s"] for r in rows if r["model"] == model]
                            self.assertEqual(values[0], values[1])


if __name__ == "__main__":
    unittest.main()
