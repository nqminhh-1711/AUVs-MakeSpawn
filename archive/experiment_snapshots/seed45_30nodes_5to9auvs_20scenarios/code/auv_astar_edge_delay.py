

import numpy as np
import heapq
from dataclasses import dataclass, field
from typing import Optional



@dataclass
class Grid:
    """Đại diện cho một ô trong lưới 3D."""
    x: int
    y: int
    z: int

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y and self.z == other.z

    def __hash__(self):
        return hash((self.x, self.y, self.z))

    def __lt__(self, other):
        return (self.x, self.y, self.z) < (other.x, other.y, other.z)

    def __repr__(self):
        return f"Grid({self.x},{self.y},{self.z})"


@dataclass
class GridNode:
    """Một nút trong cây tìm kiếm A*."""
    grid: Grid
    g: float = float('inf')   # Chi phí thực tế từ nguồn đến nút này
    h: float = 0.0             # Heuristic ước lượng đến đích
    parent: Optional['GridNode'] = field(default=None, repr=False)

    @property
    def f(self):
        """Tổng chi phí F = g + h (công thức 16 trong bài báo)."""
        return self.g + self.h

    def __lt__(self, other):
        if self.f != other.f:
            return self.f < other.f
        return self.grid < other.grid




class UnderwaterEnvironment:
    

    def __init__(self,
                 nx: int,
                 ny: int,
                 nz: int,
                 grid_size: float = 100.0,
                 current_field: Optional[np.ndarray] = None,
                 current_max: float = 0.4,
                 seed: int = 42,
                 space_size: Optional[float] = None):
        """
        Args:
            nx, ny, nz     : Số ô theo mỗi chiều
            grid_size      : Kích thước mỗi ô (mét)
            current_field  : np.ndarray shape (nx, ny, nz, 3) đọc từ dataset.
                             Nếu None → tự sinh ngẫu nhiên (chế độ fallback).
            current_max    : Vận tốc hải lưu tối đa (m/s), chỉ dùng khi
                             current_field=None.
            seed           : Random seed, chỉ dùng khi current_field=None.
            space_size     : Cạnh miền cố định; ô cuối được cắt tại biên miền.
        """
        self.nx        = nx
        self.ny        = ny
        self.nz        = nz
        self.grid_size = grid_size
        self.space_size = space_size
        if space_size is not None:
            expected_cells = int(np.ceil(space_size / grid_size))
            if space_size <= 0 or (nx, ny, nz) != (expected_cells,) * 3:
                raise ValueError("Grid dimensions must cover the fixed simulation cube exactly.")

        if current_field is not None:
          
            expected = (nx, ny, nz, 3)
            if current_field.shape != expected:
                raise ValueError(
                    f"current_field.shape phải là {expected}, "
                    f"nhận được {current_field.shape}")
            self.current        = current_field.astype(np.float64)
            self.current_source = "dataset"
        else:
         
            rng = np.random.default_rng(seed)
            self.current = rng.uniform(
                -current_max, current_max, (nx, ny, nz, 3))
            # Thành phần z nhỏ hơn do hải lưu chủ yếu nằm ngang (bài báo)
            self.current[:, :, :, 2] *= 0.2
            self.current        = self.current.astype(np.float64)
            self.current_source = "random"

    def cell_center(self, g: Grid) -> np.ndarray:
        """Physical center, including a shorter last cell when size is not divisible."""
        lower = np.array([g.x, g.y, g.z], dtype=float) * self.grid_size
        upper = lower + self.grid_size
        if self.space_size is not None:
            upper = np.minimum(upper, self.space_size)
        return (lower + upper) / 2.0

    def is_valid(self, g: Grid) -> bool:
       
        return 0 <= g.x < self.nx and 0 <= g.y < self.ny and 0 <= g.z < self.nz

    def get_current(self, g: Grid) -> np.ndarray:
        
        return self.current[g.x, g.y, g.z]

    def get_neighbors(self, g: Grid) -> list:
        
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nb = Grid(g.x + dx, g.y + dy, g.z + dz)
                    if self.is_valid(nb):
                        neighbors.append(nb)
        return neighbors




def compute_actual_velocity(env: UnderwaterEnvironment,
                            g: Grid,
                            direction: np.ndarray,
                            auv_speed: float) -> np.ndarray:
   
    v_c = env.get_current(g)
    d = direction / (np.linalg.norm(direction) + 1e-9)

    # Phương trình bậc 2 tìm alpha
    b_coef = -2.0 * np.dot(d, v_c)
    c_coef = np.dot(v_c, v_c) - auv_speed ** 2
    discriminant = b_coef ** 2 - 4.0 * c_coef

    alpha = (-b_coef + np.sqrt(max(discriminant, 0.0))) / 2.0 if discriminant >= 0 else auv_speed

    v_r = alpha * d - v_c
    v_actual = v_r + v_c          # = alpha * d
    return v_actual


def compute_grid_transition_delay(env: UnderwaterEnvironment,
                                  g_a: Grid,
                                  g_b: Grid,
                                  auv_speed: float) -> float:
    
    center_a = env.cell_center(g_a)
    center_b = env.cell_center(g_b)
    if env.space_size is not None and not np.isclose(env.space_size % env.grid_size, 0.0):
        # With shorter boundary cells, a face is not halfway between centers.
        # Split the straight segment at actual faces, using each crossed cell's current.
        direction = center_b - center_a
        distance = float(np.linalg.norm(direction))
        if distance < 1e-9:
            return 0.0
        points = [0.0, 1.0]
        source, target = (g_a.x, g_a.y, g_a.z), (g_b.x, g_b.y, g_b.z)
        for axis in range(3):
            if abs(direction[axis]) < 1e-12:
                continue
            for face in range(min(source[axis], target[axis]) + 1,
                              max(source[axis], target[axis]) + 1):
                position = (face * env.grid_size - center_a[axis]) / direction[axis]
                if 0 < position < 1:
                    points.append(float(position))
        points = sorted(set(points))
        total = 0.0
        for start, end in zip(points, points[1:]):
            if end - start < 1e-12:
                continue
            midpoint = center_a + (start + end) / 2 * direction
            indices = np.floor(midpoint / env.grid_size).astype(int)
            cell = Grid(*(int(index) for index in indices))
            velocity = compute_actual_velocity(env, cell, direction, auv_speed)
            speed = max(float(np.dot(velocity, direction / distance)), auv_speed * 0.1)
            total += (end - start) * distance / speed
        return total
    point_o  = (center_a + center_b) / 2.0

    dir_ao = point_o - center_a
    dir_ob = center_b - point_o
    dis_ao = np.linalg.norm(dir_ao)
    dis_ob = np.linalg.norm(dir_ob)

    if dis_ao < 1e-9 or dis_ob < 1e-9:
        return 0.0

    v_a = compute_actual_velocity(env, g_a, dir_ao, auv_speed)
    v_b = compute_actual_velocity(env, g_b, dir_ob, auv_speed)

    # Chiếu vận tốc lên hướng đi, đảm bảo dương
    speed_a = max(np.dot(v_a, dir_ao / dis_ao), auv_speed * 0.1)
    speed_b = max(np.dot(v_b, dir_ob / dis_ob), auv_speed * 0.1)

    return dis_ao / speed_a + dis_ob / speed_b




def compute_heuristic(env: UnderwaterEnvironment,
                      g_s: Grid,
                      g_target: Grid,
                      auv_speed: float) -> float:
    """Admissible, consistent travel-time lower bound for the 26-neighbor grid.

    The old axis-by-axis path was an upper bound and could overestimate the
    best diagonal path. A* closing nodes under that heuristic was not optimal.
    Current fields are static during one scenario; cache their maximum norm.
    """
    if not hasattr(env, "_max_current_norm"):
        env._max_current_norm = float(np.linalg.norm(env.current, axis=-1).max())
    distance = np.linalg.norm(env.cell_center(g_s) - env.cell_center(g_target))
    return float(distance / (auv_speed + env._max_current_norm))




def astar_edge_delay(env: UnderwaterEnvironment,
                     src: Grid,
                     dst: Grid,
                     auv_speed: float = 1.0) -> tuple[float, list]:
    
    if auv_speed <= 0 or not env.is_valid(src) or not env.is_valid(dst):
        raise ValueError("A* requires positive auv_speed and valid source/destination cells.")
    if src == dst:
        return 0.0, [src]

    open_dict = {}      # grid -> GridNode  (tra cứu nhanh để cập nhật g)
    close_set = set()   # Các ô đã xử lý xong
    open_heap = []      # Min-heap theo F

    start_node = GridNode(
        grid=src, g=0.0,
        h=compute_heuristic(env, src, dst, auv_speed)
    )
    heapq.heappush(open_heap, start_node)
    open_dict[src] = start_node

    while open_heap:
        current = heapq.heappop(open_heap)

        
        if current.grid in close_set:
            continue

     
        if current.grid == dst:
            path = []
            node = current
            while node is not None:
                path.append(node.grid)
                node = node.parent
            path.reverse()

           
            total_delay = sum(
                compute_grid_transition_delay(env, path[k], path[k + 1], auv_speed)
                for k in range(len(path) - 1)
            )
            return total_delay, path

        close_set.add(current.grid)

       
        for nb_grid in env.get_neighbors(current.grid):
            if nb_grid in close_set:
                continue

            g_new = current.g + compute_grid_transition_delay(
                env, current.grid, nb_grid, auv_speed)

            if nb_grid not in open_dict or g_new < open_dict[nb_grid].g:
                h_new = compute_heuristic(env, nb_grid, dst, auv_speed)
                nb_node = GridNode(grid=nb_grid, g=g_new, h=h_new, parent=current)
                open_dict[nb_grid] = nb_node
                heapq.heappush(open_heap, nb_node)

    return float('inf'), []




def build_edge_delay_matrix(
        env: UnderwaterEnvironment,
        sensor_grids: list,
        auv_speed: float = 1.0,
        verbose: bool = True
) -> tuple[np.ndarray, list]:
    
    n = len(sensor_grids)
    delay_matrix = np.zeros((n, n), dtype=np.float64)
    paths = [[None] * n for _ in range(n)]

    if verbose:
        print(f"  Tính delay_matrix ({n}×{n}) — {n*(n-1)} cặp node...")

    for i in range(n):
        paths[i][i] = [sensor_grids[i]]            # delay[i][i] = 0 (mặc định)
        for j in range(n):
            if i == j:
                continue
            delay, path = astar_edge_delay(
                env, sensor_grids[i], sensor_grids[j], auv_speed)
            delay_matrix[i][j] = delay
            paths[i][j] = path if path else None

            if verbose:
                status = f"{delay:.1f}s" if delay < float('inf') else "INF"
                print(f"    [{i}→{j}] delay={status:>10}  path={len(path)} grids")

    return delay_matrix, paths


def get_submatrix_for_auv(delay_matrix: np.ndarray,
                          node_indices: list) -> np.ndarray:
    
    idx = np.array(node_indices)
    return delay_matrix[np.ix_(idx, idx)]


# ─────────────────────────────────────────────
#  MAIN — Demo đọc từ dataset
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import sys
    import argparse

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Algorithm 1 (A*): tính delay_matrix từ dataset")
    parser.add_argument("--dataset_dir",   type=str,   default="dataset",
                        help="Thư mục dataset (mặc định: dataset)")
    parser.add_argument("--scenario_id",   type=int,   default=0,
                        help="ID scenario cần chạy (mặc định: 0)")
    parser.add_argument("--auv_speed",     type=float, default=None,
                        help="Override vận tốc AUV m/s (mặc định: dùng từ metadata)")
    parser.add_argument("--use_saved",     action="store_true",
                        help="Dùng delay_matrix đã lưu trong dataset, bỏ qua A*")
    parser.add_argument("--random",        action="store_true",
                        help="Chế độ fallback: sinh môi trường ngẫu nhiên (không cần dataset)")
    args = parser.parse_args()

    print("=" * 62)
    print("  A* Edge Delay → delay_matrix for closed-depot makespan")
    print("=" * 62)

    
    if not args.random:
        # Import ScenarioLoader từ generate_dataset
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        try:
            from generate_dataset import ScenarioLoader
        except ImportError:
            print("  [ERROR] Không tìm thấy generate_dataset.py.")
            print("  Hãy chạy: python generate_dataset.py trước,")
            print("  hoặc dùng --random để sinh môi trường ngẫu nhiên.")
            sys.exit(1)

       
        print(f"\nChế độ: đọc từ dataset '{args.dataset_dir}'")
        loader   = ScenarioLoader(args.dataset_dir)
        scenario = loader.load(args.scenario_id)
        meta     = scenario.metadata

        print(f"  Scenario {args.scenario_id}:")
        print(f"    n_nodes      = {meta['n_nodes']}")
        print(f"    n_auvs       = {meta['n_auvs']}")
        print(f"    grid_dims    = {meta['grid_dims']}")
        print(f"    grid_size    = {meta['grid_size_m']}m")
        print(f"    auv_speed    = {meta['auv_speed_ms']}m/s")
        print(f"    current_max  = {meta['current_max_ms']}m/s")
        print(f"    current_field: {scenario.env.current.shape}")

        
        if args.use_saved:
            print(f"\n  Dùng delay_matrix đã lưu trong dataset (bỏ qua A*)")
            delay_matrix = scenario.delay_matrix
            paths        = None   # không có paths khi dùng saved matrix
        else:
            # Chạy lại A* (có thể override auv_speed)
            auv_speed = args.auv_speed or meta["auv_speed_ms"]
            if args.auv_speed:
                print(f"\n  Override auv_speed: {meta['auv_speed_ms']} → {auv_speed} m/s")

            print(f"\n{'─'*62}")
            print(f"  Chạy Algorithm 1 (A*): auv_speed={auv_speed} m/s")
            delay_matrix, paths = build_edge_delay_matrix(
                scenario.env, [Grid(0, 0, 0)] + scenario.sensor_grids, auv_speed, verbose=True)

        env          = scenario.env
        sensor_grids = [Grid(0, 0, 0)] + scenario.sensor_grids

   
    else:
        print("\nChế độ: sinh ngẫu nhiên (fallback)")
        NX, NY, NZ = 10, 10, 10
        GRID_SIZE  = 100.0
        AUV_SPEED  = args.auv_speed or 1.0
        N_NODES    = 6

        env = UnderwaterEnvironment(
            NX, NY, NZ, GRID_SIZE,
            current_max=0.4, seed=42)
        print(f"  current_source: {env.current_source}")
        print(f"  current_field : {env.current.shape}")

        rng = np.random.default_rng(0)
        sensor_grids = [
            Grid(int(x), int(y), int(z))
            for x, y, z in rng.integers(0, [NX, NY, NZ], size=(N_NODES, 3))
        ]

        sensor_grids = [Grid(0, 0, 0)] + sensor_grids

        print(f"\n{'─'*62}")
        print(f"  Chạy Algorithm 1 (A*): auv_speed={AUV_SPEED} m/s")
        delay_matrix, paths = build_edge_delay_matrix(
            env, sensor_grids, AUV_SPEED, verbose=True)

  
    n = len(sensor_grids)
    print(f"\n{'─'*62}")
    print("delay_matrix [giây]  (hàng = nguồn, cột = đích; N0 = depot)")
    header = "        " + "".join(f"  N{j:>2}" for j in range(n))
    print(header)
    for i in range(n):
        row = f"  N{i:<2}  |"
        for j in range(n):
            row += "    — " if i == j else f" {delay_matrix[i][j]:5.0f}"
        print(row)

    valid = delay_matrix[delay_matrix > 0]
    asymmetry = float(np.max(np.abs(delay_matrix - delay_matrix.T)))
    print(f"\n  shape     : {delay_matrix.shape}  dtype: {delay_matrix.dtype}")
    print(f"  min delay : {valid.min():.1f}s")
    print(f"  max delay : {delay_matrix.max():.1f}s")
    print(f"  asymmetry : {asymmetry:.1f}s  (delay[i→j] ≠ delay[j→i] do hải lưu)")


    print(f"\n{'─'*62}")
    print("Ví dụ trích submatrix cho bộ giải tuyến (bao gồm depot 0):")
    auv0_nodes = list(range(min(3, n)))
    sub = get_submatrix_for_auv(delay_matrix, auv0_nodes)
    print(f"  AUV 0 được giao cảm biến {auv0_nodes[1:]}; depot = 0")
    for i, ni in enumerate(auv0_nodes):
        row = "    "
        for j, nj in enumerate(auv0_nodes):
            row += "   —  " if i == j else f" {sub[i][j]:5.0f}"
        print(f"    N{ni} |{row}")

    print(f"\n{'─'*62}")
    print("delay_matrix đã sẵn sàng truyền vào bộ giải tuyến và GA-NDQN/QRDQN.")
    print("\nHướng dẫn:")
    print("  python auv_astar_edge_delay.py --dataset_dir dataset --scenario_id 0")
    print("  python auv_astar_edge_delay.py --dataset_dir dataset --scenario_id 0 --use_saved")
    print("  python auv_astar_edge_delay.py --random --auv_speed 2.0")

