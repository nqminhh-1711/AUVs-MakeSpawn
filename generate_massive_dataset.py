"""
generate_massive_dataset.py — Sinh dataset mô phỏng cho Multi-AUV Task Allocation
==========================================================================
Mỗi record = 1 scenario mô phỏng độc lập, gồm:
    - Môi trường lưới 3D với hải lưu
    - Vị trí các sensor node
    - delay_matrix tính bằng Algorithm 1 (A*)

Cấu trúc thư mục đầu ra:
    dataset/
    ├── index.json                  ← danh sách toàn bộ record + thống kê
    ├── scenario_0000/
    │   ├── metadata.json           ← cấu hình + thông tin mô tả
    │   └── arrays.npz              ← dữ liệu số (current_field, sensor_grids, delay_matrix)
    ├── scenario_0001/
    │   ├── metadata.json
    │   └── arrays.npz
    └── ...

Cách dùng:
    # Sinh 50 scenario mặc định
    python generate_massive_dataset.py

    # Tùy chỉnh
    python generate_massive_dataset.py --n_scenarios 100 --output_dir my_dataset

Cách đọc lại trong file A* / LKH / GA-NDQN:
    loader = ScenarioLoader("dataset")
    scenario = loader.load(scenario_id=5)

    env          = scenario.env            # UnderwaterEnvironment đã có current_field thực
    sensor_grids = scenario.sensor_grids   # List[Grid]
    delay_matrix = scenario.delay_matrix   # np.ndarray (N, N)
    meta         = scenario.metadata       # dict

Yêu cầu:
    pip install numpy
    File auv_astar_edge_delay.py phải nằm cùng thư mục
"""

import os
import sys
import json
import hashlib
import argparse
import datetime
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))
from auv_astar_edge_delay import (
    UnderwaterEnvironment, Grid,
    build_edge_delay_matrix
)


# ══════════════════════════════════════════════════════════════
#  CẤU HÌNH SINH DỮ LIỆU
# ══════════════════════════════════════════════════════════════

# Không gian tham số — mỗi scenario lấy 1 tổ hợp ngẫu nhiên
PARAM_SPACE = {
    # Số sensor node (từ 10 đến 100)
    "n_nodes":    [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],

    # Số AUV (từ 4 đến 20)
    "n_auvs":     [4, 6, 8, 10, 12, 14, 16, 18, 20],

    # Kích thước lưới ô (mét) — ảnh hưởng độ mịn path planning
    "grid_size":  [100.0, 125.0, 200.0],

    # Vận tốc tĩnh AUV (m/s) — Table I: 1–3 m/s
    "auv_speed":  [1.0, 1.5, 2.0, 2.5, 3.0],

    # Vận tốc hải lưu tối đa (m/s) — Table I: 0.2–1 m/s
    "current_max":[0.2, 0.4, 0.6, 0.8, 1.0],
}

# Kích thước không gian mô phỏng cố định: 2000×2000×2000 m
# Số ô theo mỗi chiều = 2000 / grid_size
SPACE_SIZE_M = 2000.0

# Tham số mô hình năng lượng AUV — hằng số phần cứng, cố định cho mọi scenario
# P_move(v) = alpha × v³ + beta  (cubic hydrodynamics)
ENERGY_DEFAULTS = {
    "alpha":              0.5,      # W·s³/m³ — hệ số kéo thủy động học
    "beta":               20.0,     # W       — công suất đẩy tĩnh
    "p_hover_W":          10.0,     # W       — công suất lơ lửng/thu thập dữ liệu
    "p_comm_W":           5.0,      # W       — công suất modem acoustic TX
    "t_collect_s":        30.0,     # s       — thời gian thu thập cố định mỗi node
    "bandwidth_bps":      1000.0,  # bits/s  — băng thông kênh acoustic
    "data_size_min_bits": 1000,    # bits    — kích thước dữ liệu tối thiểu mỗi node
    "data_size_max_bits": 50000,   # bits    — kích thước dữ liệu tối đa mỗi node
}


# ══════════════════════════════════════════════════════════════
#  DATACLASS: SCENARIO
# ══════════════════════════════════════════════════════════════

@dataclass
class Scenario:
    """
    Một record dữ liệu đầu vào hoàn chỉnh.

    Attributes:
        scenario_id   : Chỉ số record (0-based)
        metadata      : dict cấu hình và thông tin mô tả
        env           : UnderwaterEnvironment đã được khởi tạo với current_field thực
        sensor_grids  : List[Grid] vị trí các sensor node
        delay_matrix  : np.ndarray (N, N) từ Algorithm 1 (A*)
    """
    scenario_id  : int
    metadata     : dict
    env          : UnderwaterEnvironment
    sensor_grids : list
    delay_matrix : np.ndarray


# ══════════════════════════════════════════════════════════════
#  SINH 1 SCENARIO
# ══════════════════════════════════════════════════════════════

def generate_scenario(scenario_id: int,
                      seed: int,
                      n_nodes: int,
                      n_auvs: int,
                      grid_size: float,
                      auv_speed: float,
                      current_max: float,
                      comm_radius: float = 100.0,
                      alpha: float = ENERGY_DEFAULTS["alpha"],
                      beta: float = ENERGY_DEFAULTS["beta"],
                      p_hover_W: float = ENERGY_DEFAULTS["p_hover_W"],
                      p_comm_W: float = ENERGY_DEFAULTS["p_comm_W"],
                      t_collect_s: float = ENERGY_DEFAULTS["t_collect_s"],
                      bandwidth_bps: float = ENERGY_DEFAULTS["bandwidth_bps"],
                      data_size_min_bits: int = ENERGY_DEFAULTS["data_size_min_bits"],
                      data_size_max_bits: int = ENERGY_DEFAULTS["data_size_max_bits"],
                      verbose: bool = False) -> Scenario:
    """
    Sinh 1 scenario hoàn chỉnh.

    Luồng:
        1. Tính số ô theo mỗi chiều từ grid_size
        2. Sinh current_field ngẫu nhiên (nx×ny×nz×3)
        3. Tạo UnderwaterEnvironment với current_field đó
        4. Đặt sensor node ngẫu nhiên
        5. Chạy Algorithm 1 (A*) tính delay_matrix
        6. Đóng gói thành Scenario

    Args:
        scenario_id        : Chỉ số record
        seed               : Random seed đảm bảo tái tạo được
        n_nodes            : Số sensor node
        n_auvs             : Số AUV
        grid_size          : Kích thước ô (mét)
        auv_speed          : Vận tốc AUV (m/s)
        current_max        : Vận tốc hải lưu tối đa (m/s)
        alpha              : Hệ số kéo thủy động (W·s³/m³) cho P_move
        beta               : Công suất đẩy tĩnh (W) cho P_move
        p_hover_W          : Công suất lơ lửng (W)
        p_comm_W           : Công suất truyền thông (W)
        t_collect_s        : Thời gian thu thập dữ liệu mỗi node (s)
        bandwidth_bps      : Băng thông acoustic (bits/s)
        data_size_min_bits : Kích thước dữ liệu tối thiểu mỗi node (bits)
        data_size_max_bits : Kích thước dữ liệu tối đa mỗi node (bits)
        verbose            : In tiến độ

    Returns:
        Scenario đầy đủ
    """
    rng = np.random.default_rng(seed)

    # ── Bước 1: Tính kích thước lưới ──────────────────────────
    n_cells = max(4, int(SPACE_SIZE_M / grid_size))   # số ô mỗi chiều
    nx, ny, nz = n_cells, n_cells, n_cells

    # ── Bước 2: Sinh hải lưu ──────────────────────────────────
    # Thành phần ngang (x, y) dao động trong [-current_max, +current_max]
    # Thành phần đứng (z) nhỏ hơn 5× do hải lưu chủ yếu nằm ngang (bài báo)
    current_field = rng.uniform(
        -current_max, current_max, (nx, ny, nz, 3)).astype(np.float32)
    current_field[:, :, :, 2] *= 0.2   # giảm thành phần z

    # ── Bước 3: Tạo môi trường ────────────────────────────────
    env = UnderwaterEnvironment.__new__(UnderwaterEnvironment)
    env.nx         = nx
    env.ny         = ny
    env.nz         = nz
    env.grid_size  = grid_size
    env.current    = current_field.astype(np.float64)

    # ── Bước 4: Đặt sensor node ───────────────────────────────
    # Đảm bảo không có 2 node trùng vị trí
    positions = set()
    sensor_grids = []
    max_tries = n_nodes * 20
    tries = 0
    while len(sensor_grids) < n_nodes and tries < max_tries:
        x = int(rng.integers(0, nx))
        y = int(rng.integers(0, ny))
        z = int(rng.integers(0, nz))
        if (x, y, z) not in positions:
            positions.add((x, y, z))
            sensor_grids.append(Grid(x, y, z))
        tries += 1

    if len(sensor_grids) < n_nodes:
        raise ValueError(
            f"Không đủ ô để đặt {n_nodes} node trong lưới {nx}×{ny}×{nz}. "
            f"Giảm n_nodes hoặc giảm grid_size.")

    # ── Bước 5: Chạy Algorithm 1 (A*) ─────────────────────────
    if verbose:
        print(f"  [Scenario {scenario_id:04d}] "
              f"n={n_nodes} auvs={n_auvs} gs={grid_size:.0f}m "
              f"v_auv={auv_speed}m/s v_cur={current_max}m/s "
              f"grid={nx}×{ny}×{nz}")

    delay_matrix, _ = build_edge_delay_matrix(
        env, sensor_grids, auv_speed, verbose=False)

    # ── Bước 6: Tạo metadata ──────────────────────────────────
    sensor_coords = [[g.x, g.y, g.z] for g in sensor_grids]

    # Sinh kích thước dữ liệu ngẫu nhiên cho từng node (bits)
    data_sizes_bits = rng.integers(
        data_size_min_bits, data_size_max_bits + 1,
        size=n_nodes).tolist()

    # P_move phụ thuộc vào tốc độ AUV của scenario này
    p_move_W = alpha * (auv_speed ** 3) + beta

    metadata = {
        # Định danh
        "scenario_id"   : scenario_id,
        "seed"          : seed,
        "created_at"    : datetime.datetime.now().isoformat(timespec="seconds"),

        # Cấu hình môi trường
        "grid_dims"     : [nx, ny, nz],
        "grid_size_m"   : grid_size,
        "space_size_m"  : SPACE_SIZE_M,
        "current_max_ms": current_max,

        # Cấu hình AUV và node
        "n_nodes"       : n_nodes,
        "n_auvs"        : n_auvs,
        "auv_speed_ms"  : auv_speed,
        "comm_radius_m" : comm_radius,
        "sensor_grids"  : sensor_coords,   # List[[x,y,z]]

        # Mô hình năng lượng AUV — dùng cho compute_energy() trong auv_lkh_path_delay.py
        "energy_model": {
            "alpha":              alpha,          # W·s³/m³
            "beta":               beta,           # W
            "p_move_W":           p_move_W,       # = alpha×v³+beta, đặc trưng cho scenario này
            "p_hover_W":          p_hover_W,      # W
            "p_comm_W":           p_comm_W,       # W
            "t_collect_s":        t_collect_s,    # s/node
            "bandwidth_bps":      bandwidth_bps,  # bits/s
            "data_sizes_bits":    data_sizes_bits, # List[int], 1 giá trị mỗi node
        },

        # Thống kê delay_matrix
        "delay_stats": {
            "min_s"   : float(delay_matrix[delay_matrix > 0].min()),
            "max_s"   : float(delay_matrix.max()),
            "mean_s"  : float(delay_matrix[delay_matrix > 0].mean()),
            "asymmetry": float(np.max(np.abs(
                delay_matrix - delay_matrix.T))),
        },

        # Checksum để xác minh tính toàn vẹn file
        "checksum_sha256": _checksum(delay_matrix),
    }

    return Scenario(
        scenario_id  = scenario_id,
        metadata     = metadata,
        env          = env,
        sensor_grids = sensor_grids,
        delay_matrix = delay_matrix,
    )


def _checksum(arr: np.ndarray) -> str:
    """Tính SHA-256 của numpy array để xác minh tính toàn vẹn."""
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


# ══════════════════════════════════════════════════════════════
#  LƯU / ĐỌC SCENARIO
# ══════════════════════════════════════════════════════════════

def save_scenario(scenario: Scenario, output_dir: str) -> str:
    """
    Lưu 1 scenario ra disk.

    Cấu trúc:
        output_dir/
        └── scenario_XXXX/
            ├── metadata.json    ← cấu hình, thống kê, checksum
            └── arrays.npz       ← current_field, sensor_grids, delay_matrix

    Args:
        scenario   : Scenario cần lưu
        output_dir : Thư mục gốc dataset

    Returns:
        scenario_dir : Đường dẫn thư mục của scenario vừa lưu
    """
    scenario_dir = os.path.join(
        output_dir, f"scenario_{scenario.scenario_id:04d}")
    os.makedirs(scenario_dir, exist_ok=True)

    # ── Lưu metadata.json ──────────────────────────────────────
    meta_path = os.path.join(scenario_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(scenario.metadata, f, indent=2, ensure_ascii=False)

    # ── Lưu arrays.npz ────────────────────────────────────────
    # current_field : float32 để tiết kiệm dung lượng (~3× so với float64)
    # sensor_grids  : int16   đủ cho lưới tối đa 1000 ô
    # delay_matrix  : float64 giữ độ chính xác cho tính toán
    sensor_arr = np.array(
        [[g.x, g.y, g.z] for g in scenario.sensor_grids],
        dtype=np.int16)

    npz_path = os.path.join(scenario_dir, "arrays.npz")
    np.savez_compressed(
        npz_path,
        current_field = scenario.env.current.astype(np.float32),
        sensor_grids  = sensor_arr,
        delay_matrix  = scenario.delay_matrix.astype(np.float64),
    )

    return scenario_dir


def load_scenario(scenario_dir: str) -> Scenario:
    """
    Đọc 1 scenario từ disk.

    Args:
        scenario_dir : Đường dẫn thư mục scenario
                       (ví dụ: "dataset/scenario_0005")

    Returns:
        Scenario với env, sensor_grids, delay_matrix đã được khởi tạo đầy đủ

    Ví dụ:
        scenario = load_scenario("dataset/scenario_0005")
        delay_matrix = scenario.delay_matrix      # dùng ngay cho LKH/GA-NDQN
        env          = scenario.env               # dùng cho A* nếu cần
    """
    # ── Đọc metadata ──────────────────────────────────────────
    meta_path = os.path.join(scenario_dir, "metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # ── Đọc arrays ────────────────────────────────────────────
    npz_path = os.path.join(scenario_dir, "arrays.npz")
    data     = np.load(npz_path)

    current_field = data["current_field"].astype(np.float64)
    sensor_arr    = data["sensor_grids"]
    delay_matrix  = data["delay_matrix"]

    # ── Kiểm tra checksum ─────────────────────────────────────
    actual_checksum = _checksum(delay_matrix)
    stored_checksum = meta.get("checksum_sha256", "")
    if stored_checksum and actual_checksum != stored_checksum:
        raise ValueError(
            f"Checksum không khớp tại {scenario_dir}! "
            f"File có thể bị hỏng.")

    # ── Tái tạo UnderwaterEnvironment ─────────────────────────
    nx, ny, nz = meta["grid_dims"]
    env = UnderwaterEnvironment.__new__(UnderwaterEnvironment)
    env.nx        = nx
    env.ny        = ny
    env.nz        = nz
    env.grid_size = meta["grid_size_m"]
    env.current   = current_field

    # ── Tái tạo sensor_grids ──────────────────────────────────
    sensor_grids = [Grid(int(r[0]), int(r[1]), int(r[2]))
                    for r in sensor_arr]

    return Scenario(
        scenario_id  = meta["scenario_id"],
        metadata     = meta,
        env          = env,
        sensor_grids = sensor_grids,
        delay_matrix = delay_matrix,
    )


# ══════════════════════════════════════════════════════════════
#  CLASS LOADER — tiện ích đọc dataset
# ══════════════════════════════════════════════════════════════

class ScenarioLoader:
    """
    Tiện ích đọc dataset. Dùng trong file A*, LKH, GA-NDQN.

    Ví dụ:
        loader = ScenarioLoader("dataset")
        print(f"Tổng số scenario: {len(loader)}")

        # Đọc 1 scenario theo id
        scenario = loader.load(0)
        delay_matrix = scenario.delay_matrix

        # Lọc theo điều kiện
        big_scenarios = loader.filter(n_nodes=20, n_auvs=4)
    """

    def __init__(self, dataset_dir: str):
        self.dataset_dir = dataset_dir
        index_path = os.path.join(dataset_dir, "index.json")
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"Không tìm thấy index.json tại {dataset_dir}. "
                f"Hãy chạy generate_massive_dataset.py trước.")
        with open(index_path, "r", encoding="utf-8") as f:
            self.index = json.load(f)
        self._records = self.index["records"]

    def __len__(self) -> int:
        return len(self._records)

    def __repr__(self) -> str:
        return (f"ScenarioLoader(dir='{self.dataset_dir}', "
                f"n_scenarios={len(self)})")

    def load(self, scenario_id: int) -> Scenario:
        """Đọc scenario theo ID."""
        scenario_dir = os.path.join(
            self.dataset_dir, f"scenario_{scenario_id:04d}")
        if not os.path.exists(scenario_dir):
            raise FileNotFoundError(
                f"Không tìm thấy scenario {scenario_id} tại {scenario_dir}")
        return load_scenario(scenario_dir)

    def filter(self, **kwargs) -> list:
        """
        Lọc danh sách scenario theo điều kiện.

        Ví dụ:
            # Lấy tất cả scenario có 20 node và 4 AUV
            records = loader.filter(n_nodes=20, n_auvs=4)

            # Lọc theo vận tốc AUV
            records = loader.filter(auv_speed_ms=1.0)

        Returns:
            List[dict] — danh sách metadata thỏa điều kiện
        """
        results = []
        for rec in self._records:
            if all(rec.get(k) == v for k, v in kwargs.items()):
                results.append(rec)
        return results

    def load_all(self) -> list:
        """Đọc toàn bộ dataset vào memory. Chỉ dùng khi dataset nhỏ."""
        return [self.load(rec["scenario_id"])
                for rec in self._records]

    def summary(self) -> dict:
        """Trả về thống kê tổng quan dataset."""
        return self.index.get("summary", {})


# ══════════════════════════════════════════════════════════════
#  SINH TOÀN BỘ DATASET
# ══════════════════════════════════════════════════════════════

def generate_dataset(n_scenarios: int = 40,
                     output_dir: str = "../dataset",
                     base_seed: int = 0,
                     auv_speed: Optional[float] = None,
                     n_nodes: Optional[int] = None,
                     n_auvs: Optional[int] = None,
                     current_max: Optional[float] = None,
                     comm_radius: Optional[float] = None,
                     energy_params: Optional[dict] = None,
                     verbose: bool = True) -> None:
    """
    Sinh và lưu N scenario ra disk.

    Args:
        n_scenarios   : Số scenario cần sinh
        output_dir    : Thư mục lưu dataset
        base_seed     : Seed gốc
        auv_speed     : Cố định vận tốc AUV (None = ngẫu nhiên)
        n_nodes       : Cố định số node (None = ngẫu nhiên)
        n_auvs        : Cố định số AUV (None = ngẫu nhiên)
        current_max   : Cố định vận tốc hải lưu tối đa (None = ngẫu nhiên)
        comm_radius   : Bán kính truyền thông sensor (None = dùng 100.0 mặc định)
        energy_params : Ghi đè tham số mô hình năng lượng (None = dùng ENERGY_DEFAULTS).
                        Các key hợp lệ: alpha, beta, p_hover_W, p_comm_W,
                        t_collect_s, bandwidth_bps, data_size_min_bits, data_size_max_bits
        verbose       : In tiến độ
    """
    _energy = {**ENERGY_DEFAULTS, **(energy_params or {})}
    os.makedirs(output_dir, exist_ok=True)
    meta_rng = np.random.default_rng(base_seed)

    if verbose:
        print("═" * 62)
        print(f"  generate_massive_dataset — sinh {n_scenarios} scenarios")
        print(f"  Output: {os.path.abspath(output_dir)}")
        print("═" * 62)

    records    = []
    n_success  = 0
    n_failed   = 0
    all_delays = []

    for sid in range(n_scenarios):
        # Chọn tham số: cố định hoặc ngẫu nhiên từ PARAM_SPACE
        _n_nodes     = n_nodes     or int(meta_rng.choice(PARAM_SPACE["n_nodes"]))
        _n_auvs      = n_auvs      or int(meta_rng.choice(PARAM_SPACE["n_auvs"]))
        _grid_size   = float(meta_rng.choice(PARAM_SPACE["grid_size"]))
        _auv_speed   = auv_speed   or float(meta_rng.choice(PARAM_SPACE["auv_speed"]))
        _current_max = current_max or float(meta_rng.choice(PARAM_SPACE["current_max"]))
        _comm_radius = comm_radius or 100.0
        _seed        = base_seed + sid

        try:
            scenario = generate_scenario(
                scenario_id        = sid,
                seed               = _seed,
                n_nodes            = _n_nodes,
                n_auvs             = _n_auvs,
                grid_size          = _grid_size,
                auv_speed          = _auv_speed,
                current_max        = _current_max,
                comm_radius        = _comm_radius,
                alpha              = _energy["alpha"],
                beta               = _energy["beta"],
                p_hover_W          = _energy["p_hover_W"],
                p_comm_W           = _energy["p_comm_W"],
                t_collect_s        = _energy["t_collect_s"],
                bandwidth_bps      = _energy["bandwidth_bps"],
                data_size_min_bits = _energy["data_size_min_bits"],
                data_size_max_bits = _energy["data_size_max_bits"],
                verbose            = verbose,
            )

            save_scenario(scenario, output_dir)

            records.append({
                "scenario_id"   : sid,
                "seed"          : _seed,
                "n_nodes"       : _n_nodes,
                "n_auvs"        : _n_auvs,
                "grid_size_m"   : _grid_size,
                "auv_speed_ms"  : _auv_speed,
                "current_max_ms": _current_max,
                "comm_radius_m" : _comm_radius,
                "delay_min_s"   : scenario.metadata["delay_stats"]["min_s"],
                "delay_max_s"   : scenario.metadata["delay_stats"]["max_s"],
                "delay_mean_s"  : scenario.metadata["delay_stats"]["mean_s"],
            })
            all_delays.append(scenario.metadata["delay_stats"]["mean_s"])
            n_success += 1

        except Exception as e:
            print(f"  [WARN] Scenario {sid} thất bại: {e}")
            n_failed += 1

    # ── Lưu index.json ────────────────────────────────────────
    index = {
        "generated_at"  : datetime.datetime.now().isoformat(timespec="seconds"),
        "base_seed"      : base_seed,
        "n_scenarios"   : n_success,
        "n_failed"      : n_failed,
        "param_space"   : PARAM_SPACE,
        "energy_defaults": _energy,
        "summary": {
            "n_nodes_values"    : sorted(set(r["n_nodes"]       for r in records)),
            "n_auvs_values"     : sorted(set(r["n_auvs"]        for r in records)),
            "grid_size_values"  : sorted(set(r["grid_size_m"]   for r in records)),
            "auv_speed_values"  : sorted(set(r["auv_speed_ms"]  for r in records)),
            "comm_radius_values": sorted(set(r["comm_radius_m"] for r in records)),
            "delay_mean_avg_s"  : float(np.mean(all_delays)) if all_delays else 0.0,
            "delay_mean_std_s"  : float(np.std(all_delays))  if all_delays else 0.0,
        },
        "records": records,
    }

    index_path = os.path.join(output_dir, "index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"\n{'─'*62}")
        print(f"  Hoàn thành: {n_success} scenarios, {n_failed} lỗi")
        print(f"  Delay trung bình: {index['summary']['delay_mean_avg_s']:.1f}s "
              f"± {index['summary']['delay_mean_std_s']:.1f}s")
        print(f"  index.json: {index_path}")
        # Ước tính dung lượng
        total_size = sum(
            os.path.getsize(os.path.join(root, f))
            for root, _, files in os.walk(output_dir)
            for f in files
        )
        print(f"  Dung lượng: {total_size / 1024:.1f} KB")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sinh dataset mô phỏng cho Multi-AUV Task Allocation")
    parser.add_argument("--n_scenarios", type=int,   default=40,
                        help="Số scenario cần sinh (mặc định: 40)")
    parser.add_argument("--output_dir",  type=str,   default="../dataset",
                        help="Thư mục lưu dataset (mặc định: ../dataset)")
    parser.add_argument("--base_seed",   type=int,   default=0,
                        help="Seed gốc (mặc định: 0)")
    parser.add_argument("--n_nodes",     type=int,   default=None,
                        help="Cố định số node (mặc định: ngẫu nhiên)")
    parser.add_argument("--n_auvs",      type=int,   default=None,
                        help="Cố định số AUV (mặc định: ngẫu nhiên)")
    parser.add_argument("--auv_speed",   type=float, default=None,
                        help="Cố định vận tốc AUV m/s (mặc định: ngẫu nhiên)")
    parser.add_argument("--current_max", type=float, default=None,
                        help="Cố định vận tốc hải lưu tối đa m/s (mặc định: ngẫu nhiên)")
    parser.add_argument("--comm_radius", type=float, default=None,
                        help="Bán kính truyền thông sensor node m (mặc định: 100.0)")
    parser.add_argument("--quiet",       action="store_true",
                        help="Tắt in tiến độ")
    args = parser.parse_args()

    generate_dataset(
        n_scenarios = args.n_scenarios,
        output_dir  = args.output_dir,
        base_seed   = args.base_seed,
        n_nodes     = args.n_nodes,
        n_auvs      = args.n_auvs,
        auv_speed   = args.auv_speed,
        current_max = args.current_max,
        comm_radius = args.comm_radius,
        verbose     = not args.quiet,
    )

    # ── Demo đọc lại ──────────────────────────────────────────
    print(f"\n{'─'*62}")
    print("Demo đọc lại dataset:")

    loader = ScenarioLoader(args.output_dir)
    print(f"  {loader}")
    print(f"  Summary: {loader.summary()}")

    # Đọc scenario đầu tiên
    s = loader.load(0)
    print(f"\n  Scenario 0:")
    print(f"    n_nodes      = {s.metadata['n_nodes']}")
    print(f"    n_auvs       = {s.metadata['n_auvs']}")
    print(f"    grid_size    = {s.metadata['grid_size_m']}m")
    print(f"    auv_speed    = {s.metadata['auv_speed_ms']}m/s")
    print(f"    current_field: {s.env.current.shape} float64")
    print(f"    sensor_grids : {s.sensor_grids}")
    print(f"    delay_matrix : {s.delay_matrix.shape} float64")
    print(f"    delay range  : "
          f"{s.metadata['delay_stats']['min_s']:.1f}s – "
          f"{s.metadata['delay_stats']['max_s']:.1f}s")

    # Lọc theo điều kiện
    filtered = loader.filter(n_auvs=3)
    print(f"\n  Scenarios có n_auvs=3: {len(filtered)} records")
