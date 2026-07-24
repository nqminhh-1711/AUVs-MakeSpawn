

import numpy as np
import elkai
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional


# ─────────────────────────────────────────────
#  BUILD ENERGY COST MATRIX
# ─────────────────────────────────────────────

def build_energy_cost_matrix(
        delay_matrix: np.ndarray,
        auv_speed: float,
        alpha: float = 0.5,
        beta: float = 20.0,
) -> np.ndarray:
    
    p_move = alpha * (auv_speed ** 3) + beta
    return delay_matrix * p_move




def compute_path_delay(
        delay_matrix: np.ndarray,
        node_indices: list,
        runs: int = 10,
        optimize_for: str = "energy",
        auv_speed: float = 1.5,
        alpha: float = 0.5,
        beta: float = 20.0,
) -> tuple[float, list]:
   
   
    if optimize_for == "energy":
        cost_matrix = build_energy_cost_matrix(delay_matrix, auv_speed, alpha, beta)
    else:
        cost_matrix = delay_matrix

    n_assigned = len(node_indices)

   
    if n_assigned == 0:
        return 0.0, []
    if n_assigned == 1:
        return 0.0, list(node_indices)

  
    if n_assigned == 2:
        i, j = node_indices[0], node_indices[1]
        c_ij = cost_matrix[i, j]
        c_ji = cost_matrix[j, i]
        if c_ij <= c_ji:
            return c_ij, [i, j]
        else:
            return c_ji, [j, i]

    idx = np.array(node_indices, dtype=int)
    sub = cost_matrix[np.ix_(idx, idx)]

   
    scale = 10
    sub_int = np.round(sub * scale).astype(int)

   
    np.fill_diagonal(sub_int, 0)

 
    dm = elkai.DistanceMatrix(sub_int.tolist())
    local_tour = dm.solve_tsp(runs=runs)
    


    if len(local_tour) > 1 and local_tour[0] == local_tour[-1]:
        local_tour = local_tour[:-1]

    
    visit_order = [node_indices[i] for i in local_tour]

 
    path_cost = sum(
        cost_matrix[visit_order[k], visit_order[k + 1]]
        for k in range(len(visit_order) - 1)
    )

    return path_cost, visit_order




def compute_path_energy(
        delay_matrix: np.ndarray,
        node_indices: list,
        data_sizes: np.ndarray,
        auv_speed: float = 1.5,
        alpha: float = 0.5,
        beta: float = 20.0,
        p_hover: float = 10.0,
        p_comm: float = 5.0,
        t_collect: float = 30.0,
        bandwidth: float = 1e3,
        runs: int = 10
) -> tuple[float, list]:
    
    # Use energy-optimized path
    travel_cost, visit_order = compute_path_delay(
        delay_matrix, node_indices, runs=runs,
        optimize_for="energy",
        auv_speed=auv_speed, alpha=alpha, beta=beta)

    # travel_cost is now the energy cost of travel in Joules
    # Now add hovering and communication energy
    p_move = alpha * (auv_speed ** 3) + beta
    t_travel = travel_cost / p_move if p_move > 0 else 0.0
    t_hover = len(node_indices) * t_collect
    t_comm = float(np.sum(data_sizes[node_indices])) / bandwidth

    total_energy = (p_move * t_travel +
                   p_hover * t_hover +
                   p_comm * t_comm)

    return total_energy, visit_order




def compute_energy(
        path_delay:  float,
        node_indices: list,
        data_sizes:  np.ndarray,
        auv_speed:   float,
        alpha:       float = 0.5,
        beta:        float = 20.0,
        p_hover:     float = 10.0,
        p_comm:      float = 5.0,
        t_collect:   float = 30.0,
        bandwidth:   float = 1e3,
) -> float:
    
    p_move   = alpha * (auv_speed ** 3) + beta
    t_travel = path_delay
    t_hover  = len(node_indices) * t_collect
    t_comm   = float(np.sum(data_sizes[node_indices])) / bandwidth

    return p_move * t_travel + p_hover * t_hover + p_comm * t_comm



def compute_all_auv_path_delays(
        delay_matrix: np.ndarray,
        allocation:   dict,
        runs:         int  = 10,
        verbose:      bool = True,
        optimize_for: str = "energy",
        # ── Energy model (optional) ──────────────────────────────
        data_sizes:  Optional[np.ndarray] = None,
        auv_speed:   float = 1.5,
        alpha:       float = 0.5,
        beta:        float = 20.0,
        p_hover:     float = 10.0,
        p_comm:      float = 5.0,
        t_collect:   float = 30.0,
        bandwidth:   float = 1e3,
) -> tuple[float, dict]:
   
    results          = {}
    collection_delay = 0.0
    compute_e        = data_sizes is not None

    for auv_id, nodes in allocation.items():
        path_delay, visit_order = compute_path_delay(
            delay_matrix, nodes, runs=runs,
            optimize_for=optimize_for,
            auv_speed=auv_speed, alpha=alpha, beta=beta)

        energy = (
            compute_energy(
                path_delay, nodes, data_sizes,
                auv_speed, alpha, beta, p_hover, p_comm, t_collect, bandwidth,
            )
            if compute_e else None
        )

        results[auv_id] = {
            "path_delay":  path_delay,
            "visit_order": visit_order,
            "energy":      energy,
        }
        if path_delay > collection_delay:
            collection_delay = path_delay

        if verbose:
            order_str = " → ".join(f"N{n}" for n in visit_order)
            energy_str = f"  |  energy={energy:.1f}J" if compute_e else ""
            print(f"  AUV {auv_id}: nodes={nodes}  |  "
                  f"order=[{order_str}]  |  delay={path_delay:.1f}s{energy_str}")

    if verbose:
        bottleneck = max(results, key=lambda k: results[k]["path_delay"])
        print(f"\n  delay_φ = max delay = AUV {bottleneck}: "
              f"{collection_delay:.1f}s  →  reward = {-collection_delay:.1f}")

    return collection_delay, results



def visualize_allocation(
        sensor_positions: np.ndarray,
        allocation: dict,
        results: dict,
        collection_delay: float,
        title: str = "Multi-AUV Task Allocation — LKH Path Delay",
        save_path: str = "../result/auv_lkh_allocation.png"
):
   
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10.colors
    pos = sensor_positions[:, :2]   # Dùng 2 chiều đầu tiên (x, y)

    # Vẽ đường đi từng AUV
    for auv_id, data in results.items():
        order = data["visit_order"]
        color = colors[auv_id % len(colors)]
        delay = data["path_delay"]

        if len(order) < 2:
            continue

        for k in range(len(order) - 1):
            src, dst = order[k], order[k + 1]
            x_vals = [pos[src, 0], pos[dst, 0]]
            y_vals = [pos[src, 1], pos[dst, 1]]
            ax.annotate(
                "", xy=(pos[dst, 0], pos[dst, 1]),
                xytext=(pos[src, 0], pos[src, 1]),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color, lw=2.0,
                    connectionstyle="arc3,rad=0.12"
                )
            )
            # Đánh số thứ tự trên cạnh
            mx = (pos[src, 0] + pos[dst, 0]) / 2
            my = (pos[src, 1] + pos[dst, 1]) / 2
            ax.text(mx, my, str(k + 1), fontsize=8,
                    color=color, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2',
                              fc='white', ec=color, alpha=0.8))

    
    for i, (x, y) in enumerate(pos):
        # Xác định AUV được giao node này
        owner = next((aid for aid, ns in allocation.items() if i in ns), -1)
        c = colors[owner % len(colors)] if owner >= 0 else 'gray'
        ax.scatter(x, y, s=200, color=c, zorder=5,
                   edgecolors='black', linewidths=1.5)
        ax.text(x, y + 0.015 * pos.max(),
                f"N{i}", fontsize=10, fontweight='bold',
                ha='center', va='bottom')

    # Legend
    patches = [
        mpatches.Patch(
            color=colors[aid % len(colors)],
            label=f"AUV {aid} — nodes {allocation[aid]} — "
                  f"{results[aid]['path_delay']:.0f}s"
        )
        for aid in sorted(results)
    ]
    ax.legend(handles=patches, loc='upper left', fontsize=9)

    ax.set_title(f"{title}\nCollection delay (max) = {collection_delay:.1f}s",
                 fontsize=12, fontweight='bold')
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Đã lưu hình: {save_path}")



if __name__ == "__main__":
    import sys
    import os
    import argparse
    sys.path.insert(0, os.path.dirname(__file__))

    from generate_dataset import ScenarioLoader

    print("=" * 64)
    print("  Algorithm 2: LKH Path Delay (elkai) for Multi-AUV UWSNs")
    print("=" * 64)

    
    parser = argparse.ArgumentParser(
        description="LKH Path Delay — đọc dữ liệu từ dataset")
    parser.add_argument("--dataset_dir",  type=str, default="../dataset",
                        help="Thư mục dataset (mặc định: ../dataset)")
    parser.add_argument("--scenario_id",  type=int, default=0,
                        help="ID scenario cần chạy (mặc định: 0)")
    args = parser.parse_args()

    
    print(f"\nBước 1 — Đọc dữ liệu từ dataset: {args.dataset_dir}")
    loader = ScenarioLoader(args.dataset_dir)
    print(f"  Dataset: {loader}")

    scenario = loader.load(args.scenario_id)

    env          = scenario.env
    sensor_grids = scenario.sensor_grids
    delay_matrix = scenario.delay_matrix
    meta         = scenario.metadata

    N_NODES   = meta["n_nodes"]
    N_AUVS    = meta["n_auvs"]
    GRID_SIZE = meta["grid_size_m"]
    AUV_SPEED = meta["auv_speed_ms"]

    sensor_positions = np.array(
        [[g.x * GRID_SIZE, g.y * GRID_SIZE, g.z * GRID_SIZE]
         for g in sensor_grids]
    )

    print(f"  Scenario {args.scenario_id}: "
          f"n_nodes={N_NODES}, n_auvs={N_AUVS}, "
          f"grid_size={GRID_SIZE}m, auv_speed={AUV_SPEED}m/s")
    print(f"  Môi trường : {env.nx}×{env.ny}×{env.nz} ô, {GRID_SIZE}m/ô")
    print(f"  Sensor nodes ({N_NODES}):", sensor_grids)

    print(f"\n  delay_matrix shape: {delay_matrix.shape}")
    print(f"  Delay range: {meta['delay_stats']['min_s']:.1f}s – "
          f"{meta['delay_stats']['max_s']:.1f}s")
    print(f"  Ví dụ delay[0→1] = {round(delay_matrix[0, 1], 1)}s")
    print(f"  Ví dụ delay[1→0] = {round(delay_matrix[1, 0], 1)}s  (≠ do hải lưu)")

  
    print("\n" + "─" * 64)
    print("Bước 2 — Algorithm 2 (LKH): tính path delay cho 1 AUV")
    # Lấy 4 node đầu (hoặc ít hơn nếu scenario nhỏ)
    sample_size = min(4, N_NODES)
    nodes_auv0  = list(range(sample_size))
    path_delay, visit_order = compute_path_delay(
        delay_matrix, nodes_auv0, runs=10)
    print(f"  AUV 0 được giao: {nodes_auv0}")
    print(f"  Thứ tự tối ưu  : {' → '.join(f'N{n}' for n in visit_order)}")
    print(f"  Path delay     : {path_delay:.1f}s")


    if len(nodes_auv0) >= 2:
        naive_delay = sum(
            delay_matrix[nodes_auv0[k], nodes_auv0[k+1]]
            for k in range(len(nodes_auv0) - 1)
        )
        print(f"  Thứ tự ban đầu : {' → '.join(f'N{n}' for n in nodes_auv0)}")
        print(f"  Delay ban đầu  : {naive_delay:.1f}s")
        if naive_delay > 0:
            improvement = (naive_delay - path_delay) / naive_delay * 100
            print(f"  Cải thiện      : {improvement:.1f}%")

  
    print("\n" + "─" * 64)
    print("Bước 3 — So sánh 2 chiến lược phân bổ:")

    # Xây dựng allocation động từ N_NODES / N_AUVS thực tế của scenario
    # Chiến lược A: chia tuần tự (node 0..k → AUV 0, node k+1..2k → AUV 1, ...)
    alloc_A = {k: [] for k in range(N_AUVS)}
    chunk = N_NODES // N_AUVS
    for i in range(N_NODES):
        alloc_A[min(i // max(chunk, 1), N_AUVS - 1)].append(i)
    alloc_A = {k: v for k, v in alloc_A.items() if v}
    print(f"\n  Chiến lược A (chia tuần tự): {alloc_A}")
    delay_A, results_A = compute_all_auv_path_delays(
        delay_matrix, alloc_A, runs=10, verbose=True)

    # Chiến lược B: chia xen kẽ (node 0 → AUV 0, node 1 → AUV 1, ...)
    alloc_B = {k: [] for k in range(N_AUVS)}
    for i in range(N_NODES):
        alloc_B[i % N_AUVS].append(i)
    alloc_B = {k: v for k, v in alloc_B.items() if v}
    print(f"\n  Chiến lược B (chia xen kẽ): {alloc_B}")
    delay_B, results_B = compute_all_auv_path_delays(
        delay_matrix, alloc_B, runs=10, verbose=True)

    print("\n" + "─" * 64)
    print("Kết quả so sánh:")
    print(f"  Chiến lược A — delay_φ = {delay_A:.1f}s")
    print(f"  Chiến lược B — delay_φ = {delay_B:.1f}s")
    winner = "A" if delay_A < delay_B else "B"
    print(f"  Chiến lược tốt hơn: {winner}")
    print(f"\n  → GA-NDQN sẽ dùng reward = -delay_φ để học chiến lược tốt nhất")

    


    print("\n" + "─" * 64)
    print("Interface tích hợp với GA-NDQN (Algorithm 3):")
    print("""
    # Gọi 1 lần trước vòng lặp:
    delay_matrix, _ = build_edge_delay_matrix(env, sensor_grids, auv_speed)

    # Trong mỗi bước của GA-NDQN, sau khi có chiến lược φ:
    collection_delay, results = compute_all_auv_path_delays(
        delay_matrix, allocation_phi, runs=10, verbose=False)

    """)

    print("Hoàn thành!")
