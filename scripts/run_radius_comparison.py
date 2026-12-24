"""Reproduce the three radius strategies on the previously used frozen dataset."""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "code"))
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "result"
OUT = ROOT / 'radius_comparison_42_43_44'
DATA = ROOT / 'mm_ga_comparison_42_43_44' / 'dataset'
MODELS = {'mm_ga': 'auv_mm_ga_w_radi.py', 'ndqn': 'auv_ga_ndqn_w_radi.py',
          'qrdqn': 'auv_ga_qrdqn_w_radi.py'}
SEEDS = [42, 43, 44]


def main():
    OUT.mkdir(exist_ok=True)
    config = dict(seeds=SEEDS, dataset=str(DATA), scenario_id=0, radius_m=100,
                  generations=150, pop_size=100, total_steps=10000,
                  drl_ga_pop=20, drl_ga_generations=30, lkh_runs=2,
                  parent_selection='tournament', device='cpu',
                  convergence_scope='Center objective; radius is final route post-processing only',
                  comparison_scope='Same dataset and seeds; different search budgets, not equal compute')
    (OUT / 'run_config.json').write_text(json.dumps(config, indent=2))
    rows, curves = [], []
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for model, script in MODELS.items():
        for seed in SEEDS:
            folder = OUT / f'seed_{seed}' / model
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / 'communication_solution.json').exists():
                command = [sys.executable, str(Path(__file__).resolve().parents[1] / "code" / script), '--dataset-dir', str(DATA),
                           '--seed', str(seed), '--radius', '100', '--device', 'cpu',
                           '--output-dir', str(folder)]
                print(f'RUN {model} seed={seed}', flush=True)
                started = time.perf_counter()
                with (folder / 'run.log').open('w', encoding='utf-8') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
                (folder / 'wall_time.json').write_text(json.dumps({'seconds': time.perf_counter()-started}))
            result = json.loads((folder / 'communication_solution.json').read_text())
            rows.append(dict(model=model, seed=seed, makespan_s=result['makespan_s'],
                             center_makespan_s=result['center_makespan_s'],
                             improvement_pct=100*(1-result['makespan_s']/result['center_makespan_s'])))
            history = json.loads((folder / 'convergence.json').read_text())
            for h in history:
                curves.append(dict(model=model, seed=seed, iteration=h['iteration'],
                                   elapsed_seconds=h['elapsed_seconds'],
                                   best_makespan_s=h.get('best_makespan_s', h['makespan_s'])))
            print(f'DONE {model} seed={seed}: {result["makespan_s"]:.3f} s', flush=True)
    for name, data in [('results', rows), ('convergence', curves)]:
        with (OUT / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    summary = []
    for model in MODELS:
        selected = [r for r in rows if r['model'] == model]
        summary.append(dict(model=model, mean_makespan_s=float(np.mean([r['makespan_s'] for r in selected])),
                            std_makespan_s=float(np.std([r['makespan_s'] for r in selected])),
                            mean_improvement_pct=float(np.mean([r['improvement_pct'] for r in selected]))))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    # Keep plotting in one shared entry point, including the zero-radius baseline.
    from plot_radius_methods import main as plot_methods
    plot_methods()
    print(json.dumps(summary, indent=2), flush=True)



if __name__ == '__main__':
    main()
