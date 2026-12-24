"""Paired ordinary GA / Directed-mEAX-VND-LKH experiments on frozen matrices."""
from project_paths import RESULT_DIR, DATASET_DIR
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from auv_ga import GAAlgorithm
from auv_mm_ga import MemeticGA, canonical
from dataset_makespan import generate_scenario, load_scenario, save_scenario


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path)
    parser.add_argument('--scenario-ids', type=int, nargs='+', default=[0])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--dataset-seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path(str(RESULT_DIR / 'mm_ga_comparison')))
    parser.add_argument('--generations', type=int, default=150)
    parser.add_argument('--ga-pop', type=int, default=100)
    parser.add_argument('--mm-pop', type=int, help='Must equal --ga-pop; defaults to the same size')
    parser.add_argument('--lkh-runs', type=int, default=2)
    parser.add_argument('--vnd-budget', type=int, default=2000)
    parser.add_argument('--parent-selection', choices=['random', 'tournament'], default='tournament')
    parser.add_argument('--tournament-size', type=int, default=5)
    args = parser.parse_args()
    args.mm_pop = args.ga_pop if args.mm_pop is None else args.mm_pop
    if args.mm_pop != args.ga_pop:
        parser.error('Shared initialization requires --mm-pop to equal --ga-pop.')
    args.seeds = list(dict.fromkeys(args.seeds))
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.dataset_dir or args.output/'dataset'
    if args.dataset_dir is None:
        records = []
        for sid in args.scenario_ids:
            scenario = generate_scenario(sid, args.dataset_seed+sid, 20, 4, 100., 1., .8)
            save_scenario(scenario, dataset)
            records.append(scenario.metadata)
        (dataset/'index.json').write_text(json.dumps({'records': records}, indent=2), encoding='utf-8')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(dataset_dir=str(dataset.resolve()),
                  data_source='existing frozen dataset' if args.dataset_dir else 'regenerated from run_default.py physical defaults',
                  seed_source='run_default.py SEEDS = [42, 43, 44], confirmed by user; both solvers rerun',
                  comparison_scope='Paired same matrix/seeds and LKH runs; different algorithm search budgets, not equal compute',
                  mm_elite_lkh_runs=args.lkh_runs,
                  initialization='Identical first-routing.py assignments and LKH tours; no initial VND or deduplication',
                  runtime_scope='solver.run only; excludes A*, loading and plotting')
    (args.output/'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    rows, raw, solutions = [], [], {}
    for sid in args.scenario_ids:
        scenario = load_scenario(dataset/f'scenario_{sid:04d}')
        matrix = scenario.delay_matrix
        digest = hashlib.sha256(matrix.tobytes()).hexdigest()
        for seed in args.seeds:
            pair = []
            for model in ('ga', 'mm_ga'):
                folder = args.output/f'scenario_{sid:04d}'/f'seed_{seed}'/model
                folder.mkdir(parents=True, exist_ok=True)
                solver = (GAAlgorithm(matrix, scenario.metadata['n_auvs'], pop_size=args.ga_pop,
                                      n_generations=args.generations, lkh_runs=args.lkh_runs, seed=seed)
                          if model == 'ga' else
                          MemeticGA(matrix, scenario.metadata['n_auvs'], pop_size=args.mm_pop,
                                    n_generations=args.generations, lkh_runs=args.lkh_runs,
                                    elite_lkh_runs=args.lkh_runs, vnd_budget=args.vnd_budget, seed=seed,
                                    parent_selection=args.parent_selection, tournament_size=args.tournament_size))
                result = solver.run()
                initial_routes = []
                for chromosome in solver.initial_assignments:
                    initial_routes.append(canonical([
                        solver.evaluator.path([i+1 for i, k in enumerate(chromosome) if k == owner])[1][1:-1]
                        for owner in range(scenario.metadata['n_auvs'])]))
                initialization = dict(
                    counts=solver.initialization_counts,
                    population_size=len(solver.initial_assignments),
                    assignments_sha256=hashlib.sha256(json.dumps(solver.initial_assignments).encode()).hexdigest(),
                    routes_sha256=hashlib.sha256(json.dumps(initial_routes).encode()).hexdigest(),
                    initial_makespan_s=result.history[0]['makespan_s'])
                if model == 'ga':
                    reference_initialization = initialization
                else:
                    if initialization != reference_initialization:
                        raise RuntimeError(f'Initial populations differ for scenario={sid}, seed={seed}')
                payload = dict(model=model, scenario_id=sid, seed=seed,
                               initialization=initialization,
                               delay_matrix_sha256=digest, **asdict(result))
                (folder/'solution.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
                audit = solver.evaluator.audit() if model == 'ga' else result.routing_audit
                (folder/'routing_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
                row = dict(scenario_id=sid, seed=seed, model=model, makespan_s=result.makespan_s,
                           runtime_s=result.runtime_s, delay_matrix_sha256=digest)
                rows.append(row)
                pair.append(row)
                history = result.convergence if model == 'ga' else result.history
                for i, point in enumerate(history):
                    raw.append(dict(scenario_id=sid, seed=seed, model=model,
                                    iteration=i, elapsed_seconds=point['elapsed_seconds'],
                                    makespan_s=point['makespan_s']))
                solutions[sid, seed, model] = payload
                print(f'scenario={sid} seed={seed} {model}: {result.makespan_s:.3f}s, runtime={result.runtime_s:.3f}s', flush=True)
                write_csv(args.output/'results.csv', rows)
            print(f'  improvement: {100*(pair[0]["makespan_s"]-pair[1]["makespan_s"])/pair[0]["makespan_s"]:.2f}%', flush=True)
    write_csv(args.output/'convergence.csv', raw)
    pairs = [(sid, seed) for sid in args.scenario_ids for seed in args.seeds]
    x = np.arange(len(pairs))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    colors = {'ga': '#5478b9', 'mm_ga': '#db793b'}
    labels = {'ga': 'Ordinary GA', 'mm_ga': f'MM-GA ({args.parent_selection} selection)'}
    for model, offset in [('ga', -.18), ('mm_ga', .18)]:
        subset = [next(r for r in rows if (r['scenario_id'], r['seed'], r['model']) == (*p, model)) for p in pairs]
        for ax, metric in zip(axes[:2], ['makespan_s', 'runtime_s']):
            ax.bar(x+offset, [r[metric] for r in subset], .36, label=labels[model], color=colors[model])
        curves = [[r['makespan_s'] for r in raw if (r['scenario_id'], r['seed'], r['model']) == (*p, model)] for p in pairs]
        curves = np.array(curves)
        mean, std = curves.mean(axis=0), curves.std(axis=0, ddof=1) if len(pairs)>1 else np.zeros(curves.shape[1])
        axes[2].plot(mean, label=labels[model], color=colors[model])
        axes[2].fill_between(np.arange(len(mean)), mean-std, mean+std, color=colors[model], alpha=.15)
    for ax, title in zip(axes[:2], ['Final makespan (s), lower is better', 'Solver runtime (s)']):
        ax.set_title(title)
        ax.set_xticks(x, [f'{sid}/{seed}' for sid, seed in pairs], rotation=30)
        ax.set_xlabel('Scenario / optimizer seed')
    axes[2].set_title('Best makespan: mean +/- sample SD')
    axes[2].set_xlabel('Generation (GA) / parent-pair iteration (MM-GA)')
    axes[2].set_ylabel('Makespan (s)')
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    axes[2].legend(fontsize=8)
    fig.suptitle('Identical initial populations and LKH tours; algorithm search budgets differ')
    fig.tight_layout()
    fig.savefig(args.output/'comparison.png', dpi=180)
    fig.savefig(args.output/'comparison.svg')
    plt.close(fig)
    # Time-domain convergence: no extrapolation beyond a run's measured end.
    fig, ax = plt.subplots(figsize=(9, 5))
    for model in labels:
        for p in pairs:
            points = [r for r in raw if (r['scenario_id'], r['seed'], r['model']) == (*p, model)]
            ax.step([r['elapsed_seconds'] for r in points], [r['makespan_s'] for r in points],
                    where='post', color=colors[model], alpha=.65,
                    label=labels[model] if p == pairs[0] else None)
    ax.set(xlabel='Elapsed solver time (s), including initialization', ylabel='Best makespan (s)',
           title='Measured convergence by wall time, each seed shown separately')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output/'convergence_time.png', dpi=180)
    plt.close(fig)
    summary = {}
    for model in labels:
        subset = [r for r in rows if r['model'] == model]
        summary[model] = {metric: float(np.mean([r[metric] for r in subset])) for metric in ('makespan_s', 'runtime_s')}
    improvements = [100*(solutions[*p, 'ga']['makespan_s']-solutions[*p, 'mm_ga']['makespan_s'])/
                    solutions[*p, 'ga']['makespan_s'] for p in pairs]
    summary['mean_paired_improvement_percent'] = float(np.mean(improvements))
    summary['n_pairs'] = len(pairs)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
