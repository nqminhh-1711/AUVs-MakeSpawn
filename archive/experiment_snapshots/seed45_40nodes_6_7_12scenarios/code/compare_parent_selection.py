"""Compare saved paired MM-GA experiments: random versus tournament parents."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--random-dir', type=Path, required=True)
    parser.add_argument('--tournament-dir', type=Path, required=True)
    args = parser.parse_args()
    old = json.loads((args.random_dir/'run_config.json').read_text())
    new = json.loads((args.tournament_dir/'run_config.json').read_text())
    for key in ['scenario_ids','seeds','generations','ga_pop','mm_pop','lkh_runs','vnd_budget']:
        if old[key] != new[key]:
            raise ValueError(f'Experiments differ in {key}')
    if old.get('parent_selection', 'random') != 'random' or new['parent_selection'] != 'tournament':
        raise ValueError('Expected random and tournament experiments respectively.')
    variants = [('GA', args.tournament_dir, 'ga'),
                ('MM-GA random', args.random_dir, 'mm_ga'),
                ('MM-GA tournament', args.tournament_dir, 'mm_ga')]
    pairs = [(sid, seed) for sid in new['scenario_ids'] for seed in new['seeds']]
    records, curves = [], {}
    for sid, seed in pairs:
        reference = None
        for label, folder, model in variants:
            file = folder/f'scenario_{sid:04d}'/f'seed_{seed}'/model/'solution.json'
            result = json.loads(file.read_text())
            identity = (result['initialization'], result['delay_matrix_sha256'])
            if reference is None:
                reference = identity
            if identity != reference:
                raise ValueError(f'Initialization differs for {sid}/{seed}')
            history = result['history']
            first_best = next(i for i, p in enumerate(history)
                              if p['makespan_s'] <= result['makespan_s'] + 1e-8)
            records.append(dict(scenario_id=sid, seed=seed, variant=label,
                                initial_makespan_s=history[0]['makespan_s'],
                                final_makespan_s=result['makespan_s'],
                                first_final_iteration=first_best, runtime_s=result['runtime_s']))
            curves[sid, seed, label] = [p['makespan_s'] for p in history]
    output = args.tournament_dir
    with (output/'parent_selection_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    colors = ['#5478b9', '#db793b', '#429c70']
    x = np.arange(len(pairs))
    summary = {}
    for index, (label, _, _) in enumerate(variants):
        subset = [r for r in records if r['variant'] == label]
        for ax, metric in zip(axes[:2], ['final_makespan_s','runtime_s']):
            ax.bar(x+(index-1)*.25, [r[metric] for r in subset], .25,
                   color=colors[index], label=label)
        values = np.array([curves[sid,seed,label] for sid,seed in pairs])
        mean = values.mean(axis=0)
        axes[2].plot(mean, label=label, color=colors[index])
        summary[label] = {key: float(np.mean([r[key] for r in subset]))
                          for key in ['final_makespan_s','runtime_s','first_final_iteration']}
    for ax, title in zip(axes[:2], ['Final makespan (s)', 'Solver runtime (s)']):
        ax.set_title(title)
        ax.set_xticks(x, [f'{sid}/{seed}' for sid,seed in pairs])
        ax.set_xlabel('Scenario / seed')
    axes[2].set(title='Mean best makespan; identical initialization',
                xlabel='Generation (GA) / parent-pair iteration (MM-GA)', ylabel='Makespan (s)')
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Random versus tournament parent selection; runtime measured in separate runs')
    fig.tight_layout()
    fig.savefig(output/'parent_selection_comparison.png', dpi=180)
    fig.savefig(output/'parent_selection_comparison.svg')
    plt.close(fig)
    (output/'parent_selection_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
