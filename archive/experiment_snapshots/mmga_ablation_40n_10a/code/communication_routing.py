"""Multi-shell sampling and one-step look-ahead routing, separate from A*.

Sensor IDs and physical grid IDs occupy separate namespaces. Collection is
restricted to the AUV's assignment and happens only at selected waypoints.
"""
import heapq
import math
import time

import numpy as np


def sample_candidates(positions, sensors, radii, phase=0.0):
    """Snap 1+8+16+24 samples to valid in-ball grids; small balls keep all."""
    ids = sorted(positions)
    xyz = np.array([positions[g] for g in ids], dtype=float)
    if xyz.shape != (len(ids), 3) or not len(ids) or not np.isfinite(xyz).all():
        raise ValueError('Expected finite 3D grid positions.')
    candidates, cover = {}, {g: set() for g in ids}
    for sensor, center in sensors.items():
        center = np.asarray(center, dtype=float)
        radius = float(radii[sensor])
        if center.shape != (3,) or not np.isfinite(center).all() or not math.isfinite(radius) or radius < 0:
            raise ValueError('Sensor coordinates and radii must be finite; radii nonnegative.')
        valid = np.flatnonzero(np.linalg.norm(xyz-center, axis=1) <= radius+1e-9)
        if not len(valid):
            raise ValueError(f'Sensor {sensor}: no valid grid within communication radius.')
        for index in valid:
            cover[ids[index]].add(sensor)
        if len(valid) <= 49:
            chosen = valid
        else:
            samples = [center]
            for fraction, count in ((.5, 8), (.8, 16), (1., 24)):
                for j in range(count):
                    z = 1-2*(j+.5)/count
                    rho = math.sqrt(1-z*z)
                    theta = j*math.pi*(3-math.sqrt(5))+phase
                    samples.append(center+radius*fraction*np.array([rho*math.cos(theta), rho*math.sin(theta), z]))
            chosen = sorted({int(valid[np.argmin(np.linalg.norm(xyz[valid]-q, axis=1))]) for q in samples})
        candidates[sensor] = [ids[i] for i in chosen]
    # A physical waypoint sampled for one sensor is usable for any it covers.
    selected = set(g for values in candidates.values() for g in values)
    for sensor in sensors:
        candidates[sensor] = sorted(g for g in selected if sensor in cover[g])
    return candidates, cover


def execute_route(route, candidates, cover, distance, depot, lookahead=True,
                  collect_at_depot=True):
    assigned, collected = set(route), set()
    if len(assigned) != len(route):
        raise ValueError('Repeated sensor in route.')
    current, elapsed, waypoints, served = depot, 0., [depot], []
    def collect(g):
        new = (cover.get(g, set()) & assigned)-collected
        collected.update(new)
        if new:
            served.append({'grid_id': g, 'sensors': sorted(new)})
    if collect_at_depot:
        collect(depot)
    for sensor in route:
        if sensor in collected:
            continue
        options = []
        for q in candidates[sensor]:
            first, back = distance(current, q), distance(q, depot)
            if not math.isfinite(first) or not math.isfinite(back):
                continue
            new = (cover[q] & assigned)-collected
            if sensor not in new:
                raise ValueError('Candidate does not cover target sensor.')
            score = first
            if lookahead:
                nxt = next((s for s in route if s not in collected and s not in new), None)
                second = back if nxt is None else min((distance(q, v) for v in candidates[nxt]
                    if math.isfinite(distance(v, depot))), default=math.inf)
                score += second
            if math.isfinite(score):
                options.append((score, -len(new), q, first))
        if not options:
            raise ValueError(f'Infeasible route at sensor {sensor}.')
        _, _, q, first = min(options)
        elapsed += first
        current = q
        if waypoints[-1] != q:
            waypoints.append(q)
        collect(q)
    if collected != assigned:
        raise ValueError('Not all assigned sensors were collected.')
    back = distance(current, depot)
    if not math.isfinite(back):
        raise ValueError('Depot return is unreachable.')
    elapsed += back
    if current != depot:
        waypoints.append(depot)
    return {'time_s': elapsed, 'waypoints': waypoints, 'served_at': served,
            'collected': sorted(collected)}


class GridDistances:
    """Lazy directed single-source Dijkstra on the existing environment graph.

    Edges use the project's transition-time model; no new environment or A*
    changes. Caches are instance-local, including current field and AUV speed.
    """
    def __init__(self, env, speed):
        from auv_astar_edge_delay import Grid
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError('AUV speed must be finite and positive.')
        self.env, self.speed = env, speed
        self.grids = [Grid(x,y,z) for x in range(env.nx) for y in range(env.ny)
                      for z in range(env.nz) if env.is_valid(Grid(x,y,z))]
        self.ids = {g:i for i,g in enumerate(self.grids)}
        self.positions = {i:env.cell_center(g).tolist() for i,g in enumerate(self.grids)}
        self.adjacency, self.cache = {}, {}
        self.source_runs = 0

    def edges(self, u):
        from auv_astar_edge_delay import compute_grid_transition_delay
        if u not in self.adjacency:
            g = self.grids[u]
            values = []
            for h in self.env.get_neighbors(g):
                if h not in self.ids:
                    continue
                cost = float(compute_grid_transition_delay(self.env, g, h, self.speed))
                if cost < 0 or math.isnan(cost):
                    raise ValueError('Dijkstra requires nonnegative edge times.')
                if math.isfinite(cost):
                    values.append((self.ids[h], cost))
            self.adjacency[u] = values
        return self.adjacency[u]

    def __call__(self, source, target):
        if source == target:
            return 0.
        if source not in self.cache:
            distances = np.full(len(self.grids), math.inf)
            distances[source] = 0.
            queue = [(0., source)]
            while queue:
                value, u = heapq.heappop(queue)
                if value > distances[u]:
                    continue
                for v, cost in self.edges(u):
                    trial = value+cost
                    if trial < distances[v]:
                        distances[v] = trial
                        heapq.heappush(queue, (trial, v))
            self.cache[source] = distances
            self.source_runs += 1
        return float(self.cache[source][target])


def process_routes(scenario, routes, radius=None, preserve_center=True,
                   collect_at_depot=True):
    """Post-process fixed ordered routes; never changes fitness or RL rewards."""
    from auv_astar_edge_delay import Grid
    started = time.perf_counter()
    flat = [s for route in routes for s in route]
    n = len(scenario.sensor_grids)
    if len(routes) != scenario.metadata['n_auvs'] or sorted(flat) != list(range(1,n+1)):
        raise ValueError('Routes must partition all sensors across the configured fleet.')
    oracle = GridDistances(scenario.env, float(scenario.metadata['auv_speed_ms']))
    centers = {i+1:oracle.ids[g] for i,g in enumerate(scenario.sensor_grids)}
    sensors = {s:oracle.positions[g] for s,g in centers.items()}
    if radius is None:
        radius = scenario.metadata['comm_radius_m']
    radii = dict(radius) if isinstance(radius, dict) else {s:radius for s in sensors}
    if set(radii) != set(sensors):
        raise ValueError('Provide one radius for every sensor.')
    candidates, cover = sample_candidates(oracle.positions, sensors, radii)
    depot = oracle.ids[Grid(*scenario.metadata.get('depot_grid', [0,0,0]))]
    sampling_seconds = time.perf_counter()-started
    results = []
    for route in routes:
        baseline_points = [depot, *(centers[s] for s in route), depot]
        baseline_time = sum(oracle(a,b) for a,b in zip(baseline_points,baseline_points[1:]))
        greedy = execute_route(route, candidates, cover, oracle, depot,
                               collect_at_depot=collect_at_depot)
        selected = dict(greedy)
        selected['source'] = 'multishell_lookahead'
        if preserve_center and baseline_time < greedy['time_s']:
            # The center-only schedule intentionally serves each sensor at its
            # own center, with the same original order and strict assignment.
            selected = {'time_s':baseline_time, 'waypoints':baseline_points,
                        'served_at':[{'grid_id':centers[s], 'sensors':[s]} for s in route],
                        'collected':list(route), 'source':'center_fallback'}
        selected.update(original_route=list(route), center_time_s=baseline_time,
                        greedy_time_s=greedy['time_s'], greedy=greedy)
        results.append(selected)
    return {'objective':'travel_only_makespan', 'units':'seconds', 'radius_m':radii,
            'strict_assignment':True, 'collection':'selected_waypoints_only',
            'preserve_center':preserve_center, 'collect_at_depot':collect_at_depot,
            'routes':results, 'makespan_s':max((r['time_s'] for r in results),default=0.),
            'center_makespan_s':max((r['center_time_s'] for r in results),default=0.),
            'candidates':candidates, 'cover':{g:sorted(v) for g,v in cover.items() if v},
            'grid_positions_m':oracle.positions,
            'runtime_s':time.perf_counter()-started, 'sampling_seconds':sampling_seconds,
            'shortest_path_backend':'directed_lazy_single_source_dijkstra',
            'shortest_path_sources':oracle.source_runs}
