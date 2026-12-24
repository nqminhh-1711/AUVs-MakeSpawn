"""Reproducible paired mmGA ablation on frozen datasets (resumable)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import csv
import hashlib
import json
import os
import random
import time

from project_paths import PROJECT_DIR, RESULT_DIR
from mmga_ablation import AblationMMGA, VARIANTS
from dataset_makespan import load_scenario

DATASETS = {
    '40n_10a': RESULT_DIR / 'mmga_ablation_40n_10a/dataset',
    '20n_4a': RESULT_DIR / 'seed45_20nodes_4auvs_20scenarios/dataset',
    '40n_5a': RESULT_DIR / 'seed45_40nodes_5auvs_12scenarios/dataset',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def worker(job):
    config, sid, seed, variant, output, iterations, run_hash = job
    folder = Path(output) / 'runs' / config / f'scenario_{sid:04d}' / f'seed_{seed}' / variant
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'solution.json'
    if target.exists():
        payload = json.loads(target.read_text(encoding='utf-8'))
        if payload['run_hash'] != run_hash:
            raise RuntimeError('Existing result belongs to another configuration')
        return payload['row']
    scenario = load_scenario(DATASETS[config] / f'scenario_{sid:04d}')
    solver = AblationMMGA(scenario.delay_matrix, scenario.metadata['n_auvs'],
                         variant=variant, pop_size=100, n_generations=iterations,
                         lkh_runs=2, elite_lkh_runs=2, vnd_budget=2000,
                         init_vnd_budget=200, ejection_budget=0, seed=seed,
                         parent_selection='tournament', tournament_size=5)
    result = solver.run()
    assert len(result.history) == iterations + 1
    solver.validate(result.routes)
    initial = result.history[0]['makespan_s']
    row = dict(config=config, scenario_id=sid, seed=seed, variant=variant,
               makespan_s=result.makespan_s, initial_makespan_s=initial,
               improvement_pct=100*(initial-result.makespan_s)/initial,
               runtime_s=result.runtime_s,
               initial_population_sha256=digest(solver.initial_assignments),
               matrix_sha256=hashlib.sha256(scenario.delay_matrix.tobytes()).hexdigest(),
               restarts=result.history[-1]['restarts'],
               native_calls=sum(result.routing_audit[k]['native_calls'] for k in ('regular','elite')))
    payload = dict(row=row, run_hash=run_hash, operator_calls=solver.operator_calls, **asdict(result))
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temp.replace(target)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULT_DIR/'mmga_ablation_40n_10a')
    parser.add_argument('--configs', nargs='+', choices=DATASETS, default=['40n_10a'])
    parser.add_argument('--scenarios', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    parser.add_argument('--iterations', type=int, default=150)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [*Path(PROJECT_DIR/'code').glob('*.py'), Path(__file__)]
    source_hashes = {str(p.relative_to(PROJECT_DIR)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    manifest = dict(configs=args.configs, scenarios=list(range(args.scenarios)), seeds=args.seeds,
                    iterations=args.iterations, variants=VARIANTS, pop_size=100,
                    datasets={k:str(DATASETS[k]) for k in args.configs}, source_sha256=source_hashes,
                    lkh_runs=2, elite_lkh_runs=2, vnd_budget=2000, init_vnd_budget=200,
                    ejection_budget=0, workers=args.workers,
                    objective='Center-based closed-depot makespan; communication radius NOT applied',
                    scope='Equal parent-pair iterations, not equal runtime or native evaluations',
                    no_crossover='Pass two parents unchanged to normal mutation/local-search pipeline',
                    no_vnd='All five neighborhoods bypassed, including restart VND; LKH retained',
                    timing='Four concurrent CPU workers; elapsed times include CPU contention; exploratory timing')
    run_hash = digest(manifest)
    manifest['run_hash'] = run_hash
    path=args.output/'run_config.json'
    if path.exists() and json.loads(path.read_text())['run_hash'] != run_hash:
        raise RuntimeError('Choose a new output for changed configuration/source')
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    # Preserve exact sources used for this study outside result/.
    snapshot = PROJECT_DIR/'archive/experiment_snapshots'/args.output.name
    for p in sources:
        dest=snapshot/p.relative_to(PROJECT_DIR)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists(): dest.write_bytes(p.read_bytes())
    jobs=[(c,s,seed,v,str(args.output),args.iterations,run_hash) for c in args.configs
          for s in range(args.scenarios) for seed in args.seeds for v in VARIANTS]
    random.Random(20261224).shuffle(jobs)
    started=time.perf_counter()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(worker,j) for j in jobs]
        for future in as_completed(futures):
            row=future.result()
            rows.append(row)
            print(f'{len(rows)}/{len(jobs)} {row["config"]} s{row["scenario_id"]} seed{row["seed"]} '
                  f'{row["variant"]}: {row["makespan_s"]:.2f}s; CPU-wall {row["runtime_s"]:.1f}s; '
                  f'elapsed {time.perf_counter()-started:.0f}s', flush=True)
            with (args.output/'results.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader(); writer.writerows(sorted(rows,key=lambda r:(r['config'],r['scenario_id'],r['seed'],r['variant'])))
    grouped={}
    for row in rows:
        key=row['config'],row['scenario_id'],row['seed']
        grouped.setdefault(key,[]).append(row)
    for group in grouped.values():
        assert len({r['initial_population_sha256'] for r in group})==1
        assert len({r['matrix_sha256'] for r in group})==1
        assert len({r['initial_makespan_s'] for r in group})==1
    print('COMPLETE. All paired initial populations/matrices verified.',flush=True)


if __name__=='__main__':
    main()
