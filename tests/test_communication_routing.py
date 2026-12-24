import math
import sys
from pathlib import Path
import unittest
import tempfile
import json
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
from communication_routing import sample_candidates, execute_route, GridDistances, process_routes


class CommunicationTests(unittest.TestCase):
    def test_three_entrypoints_reuse_saved_routes_without_training(self):
        from auv_astar_edge_delay import UnderwaterEnvironment, Grid
        from dataset_makespan import Scenario, save_scenario
        from radius_strategy_cli import main
        env=UnderwaterEnvironment(2,1,1,grid_size=10,current_field=np.zeros((2,1,1,3)))
        scenario=Scenario(0,{'scenario_id':0,'n_nodes':1,'n_auvs':1,'auv_speed_ms':1.,
            'comm_radius_m':0.,'grid_dims':[2,1,1],'grid_size_m':10.,
            'matrix_layout':'depot_then_sensors','depot_index':0,'depot_grid':[0,0,0]},env,[Grid(1,0,0)],
            np.array([[0.,10.],[10.,0.]]))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            save_scenario(scenario,root/'dataset')
            solution=root/'input.json'
            solution.write_text(json.dumps({'routes':{'0':{'visit_order':[0,1,0]}},'makespan_s':20.}))
            for strategy in ('mm_ga','ndqn','qrdqn'):
                with patch.object(sys,'argv',['wrapper','--dataset-dir',str(root/'dataset'),
                        '--solution-json',str(solution),'--radius','0',
                        '--output-dir',str(root/strategy)]):
                    result=main(strategy)
                self.assertAlmostEqual(result['makespan_s'],20.)
                self.assertTrue((root/strategy/'communication_solution.json').exists())

    def test_sampling_stays_in_ball_and_large_cloud(self):
        positions = {i:[x,y,z] for i,(x,y,z) in enumerate(
            ( (x,y,z) for x in range(-3,4) for y in range(-3,4) for z in range(-3,4)))}
        candidates, cover = sample_candidates(positions, {1:[0,0,0]}, {1:3.})
        self.assertLessEqual(len(candidates[1]), 49)
        self.assertEqual(len(candidates[1]), len(set(candidates[1])))
        for g in candidates[1]:
            self.assertLessEqual(np.linalg.norm(positions[g]), 3.+1e-9)
            self.assertIn(1,cover[g])
        with self.assertRaises(ValueError):
            sample_candidates({0:[0,0,0]}, {1:[2,2,2]}, {1:0})

    def test_lookahead_and_opportunistic_nonconsecutive_skip(self):
        c={1:[1,2], 2:[2,4], 3:[3]}
        cover={0:set(), 1:{1}, 2:{1,2}, 3:{3},4:{2}}
        costs={(0,1):2,(0,2):6,(1,3):20,(2,3):4,(3,0):7,
               (1,0):7,(2,0):7,(4,0):7,(3,4):20,(3,2):20}
        distance=lambda a,b:0 if a==b else costs.get((a,b),math.inf)
        r=execute_route([1,3,2],c,cover,distance,0)
        self.assertEqual(r['waypoints'],[0,2,3,0])
        self.assertEqual(r['time_s'],17)
        self.assertEqual(r['served_at'][0]['sensors'],[1,2])
        self.assertEqual(r['collected'],[1,2,3])

    def test_empty_depot_strict_assignment_unreachable(self):
        distance=lambda a,b:0 if a==b else math.inf
        self.assertEqual(execute_route([],{}, {},distance,0)['time_s'],0)
        r=execute_route([1],{1:[0]},{0:{1,2}},distance,0)
        self.assertEqual(r['collected'],[1])
        with self.assertRaises(ValueError):
            execute_route([1],{1:[1]},{1:{1}},distance,0)

    def test_real_graph_r0_and_asymmetric_source_cache(self):
        from auv_astar_edge_delay import UnderwaterEnvironment, Grid, astar_edge_delay
        from dataset_makespan import Scenario
        field=np.zeros((3,1,1,3)); field[...,0]=.2
        env=UnderwaterEnvironment(3,1,1,grid_size=10,current_field=field)
        oracle=GridDistances(env,1.)
        a,b=oracle.ids[Grid(0,0,0)],oracle.ids[Grid(2,0,0)]
        forward=oracle(a,b)
        self.assertNotEqual(forward,oracle(b,a))
        self.assertEqual(oracle.source_runs,2)
        self.assertEqual(oracle(a,b),forward)
        scenario=Scenario(0,{'n_auvs':2,'auv_speed_ms':1.,'comm_radius_m':0.},env,
                          [Grid(1,0,0),Grid(2,0,0)],np.zeros((3,3)))
        result=process_routes(scenario,[[1,2],[]],radius=0)
        self.assertAlmostEqual(result['makespan_s'],oracle(a,b)+oracle(b,a))
        self.assertEqual(result['routes'][1]['time_s'],0)
        with self.assertRaises(ValueError):
            process_routes(scenario,[[1],[1]],radius=0)


if __name__=='__main__':
    unittest.main()
