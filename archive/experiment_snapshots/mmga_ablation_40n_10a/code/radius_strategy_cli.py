"""Shared entry point for three communication-aware strategy wrappers."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1] / 'code'
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from communication_routing import process_routes


def normalize_routes(payload, fleet):
    raw = payload['routes']
    if isinstance(raw, dict):
        if {int(k) for k in raw} != set(range(fleet)):
            raise ValueError('Saved routes must contain exactly AUV IDs 0..m-1.')
        raw = [raw[str(k)] if str(k) in raw else raw[k] for k in range(fleet)]
    routes = []
    for r in raw:
        if isinstance(r, dict):
            r = r['visit_order']
            if len(r) < 2 or r[0] != 0 or r[-1] != 0:
                raise ValueError('visit_order must be a closed depot tour.')
            r = r[1:-1]
        elif r and r[0] == 0 and r[-1] == 0:
            r = r[1:-1]
        routes.append(list(r))
    return routes


def main(strategy):
    from dataset_makespan import load_scenario
    parser = argparse.ArgumentParser(description=f'{strategy}: fixed routes + multi-shell look-ahead greedy')
    parser.add_argument('--dataset-dir', '--dataset_dir', type=Path, required=True)
    parser.add_argument('--scenario-id', '--scenario_id', type=int, default=0)
    parser.add_argument('--solution-json', type=Path, help='Reuse existing ordered routes without training or optimization')
    parser.add_argument('--radius', type=float, help='Uniform radius in metres; default: dataset comm_radius_m')
    parser.add_argument('--radii-json', type=Path, help='JSON mapping sensor IDs 1..N to radii in metres')
    parser.add_argument('--output-dir', '--output_dir', type=Path,
                        default=Path(__file__).resolve().parents[2]/'result'/f'{strategy}_radius_outputs')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pop-size', type=int, default=100)
    parser.add_argument('--generations', type=int, default=150)
    parser.add_argument('--total-steps', '--total_steps', type=int, default=10000)
    parser.add_argument('--drl-ga-pop', type=int, default=20)
    parser.add_argument('--drl-ga-generations', type=int, default=30)
    parser.add_argument('--lkh-runs', type=int, default=2)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--parent-selection', choices=['random','tournament'], default='tournament')
    parser.add_argument('--no-center-fallback', action='store_true')
    parser.add_argument('--no-depot-collection', action='store_true')
    args = parser.parse_args()
    if args.radius is not None and args.radii_json:
        parser.error('Choose either --radius or --radii-json.')
    scenario = load_scenario(args.dataset_dir/f'scenario_{args.scenario_id:04d}')
    radius = ({int(k):v for k,v in json.loads(args.radii_json.read_text()).items()}
              if args.radii_json else args.radius)
    digest = hashlib.sha256(scenario.delay_matrix.tobytes()).hexdigest()
    convergence = []
    if args.solution_json:
        payload = json.loads(args.solution_json.read_text(encoding='utf-8'))
        if payload.get('delay_matrix_sha256', digest) != digest:
            raise ValueError('Saved solution belongs to a different delay matrix.')
        if payload.get('scenario_id', args.scenario_id) != args.scenario_id:
            raise ValueError('Saved solution scenario ID does not match dataset.')
    elif strategy == 'mm_ga':
        from auv_mm_ga import MemeticGA
        payload = asdict(MemeticGA(scenario.delay_matrix, scenario.metadata['n_auvs'],
            pop_size=args.pop_size, n_generations=args.generations,
            seed=args.seed, lkh_runs=args.lkh_runs, elite_lkh_runs=args.lkh_runs,
            parent_selection=args.parent_selection).run())
    else:
        if strategy == 'ndqn':
            from auv_ga_ndqn import GANDQNAlgorithm as Agent
        else:
            from auv_qrdqn_ga import GA_QRDQNAlgorithm as Agent
        agent = Agent(scenario.delay_matrix, scenario.metadata['n_auvs'],
                      output_dir=args.output_dir/'center_strategy', use_hpo=False,
                      ga_pop_size=args.drl_ga_pop, ga_generations=args.drl_ga_generations,
                      seed=args.seed, lkh_runs=args.lkh_runs, device=args.device)
        try:
            agent.train(args.total_steps)
            agent.load_best_model()
            _, makespan, routes = agent.get_best_strategy()
            payload = {'routes':routes, 'makespan_s':makespan}
            convergence = list(agent.metrics_cb.convergence)
        finally:
            agent.close()
    routes = normalize_routes(payload, scenario.metadata['n_auvs'])
    result = process_routes(scenario, routes, radius,
                            preserve_center=not args.no_center_fallback,
                            collect_at_depot=not args.no_depot_collection)
    result.update(strategy=strategy, scenario_id=args.scenario_id, seed=args.seed,
                  delay_matrix_sha256=digest,
                  original_optimizer_makespan_s=payload.get('makespan_s'),
                  scope='Post-processing only: original assignment and order, unchanged training rewards')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'center_solution.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    (args.output_dir/'convergence.json').write_text(
        json.dumps(convergence or payload.get('history', []), indent=2), encoding='utf-8')
    path = args.output_dir/'communication_solution.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f"Center: {result['center_makespan_s']:.6f} s; communication: {result['makespan_s']:.6f} s")
    print(f'Result: {path.resolve()}')
    return result
