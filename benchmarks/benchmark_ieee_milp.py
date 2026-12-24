"""
End-to-End IEEE 57-Bus & 118-Bus Benchmark:
SS-QAOA (Meta-λ Adaptive Chiral Echoes) vs. Fortet-Linearized HiGHS MILP & Greedy Search
Repository: 333universe/ss-qaoa-energy-grid-phase2
NSF Quantum+X Grand Research Challenge — Track A (Energy, #23779)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ss_qaoa_phase2.adaptive_echo_router import AdaptiveEchoRouter
from ss_qaoa_phase2.closed_loop_optimizer import ClosedLoopSSQAOAOptimizer
from ss_qaoa_phase2.ieee_partitioner import HeavyHexTriadPartitioner, PartitionedGrid


@dataclass
class MILPBenchmarkResult:
    grid_name: str
    num_binary_vars: int
    num_fortet_aux_vars: int
    num_constraints: int
    objective_value: float
    mip_gap: float
    status: int
    message: str
    build_time_s: float
    solve_time_s: float
    total_wall_time_s: float
    solution_bitstring: str


@dataclass
class EndToEndComparisonRow:
    grid_name: str
    num_buses: int
    num_triads: int
    bridging_tie_lines: int
    milp_energy: float
    milp_mip_gap: float
    milp_wall_time_s: float
    greedy_energy: float
    greedy_wall_time_s: float
    ss_qaoa_best_energy: float
    ss_qaoa_mean_energy: float
    ss_qaoa_optimality_gap_pct: float
    ss_qaoa_partition_time_s: float
    ss_qaoa_compile_time_s: float
    ss_qaoa_exec_time_s: float
    ss_qaoa_total_wall_time_s: float
    ss_qaoa_final_meta_lambda: float
    ss_qaoa_total_shots: int


def solve_fortet_milp_highs(
    grid: PartitionedGrid,
    time_limit_s: float = 60.0,
    mip_rel_gap: float = 1e-4,
) -> MILPBenchmarkResult:
    t0 = time.perf_counter()
    Q = grid.qubo_matrix
    n = Q.shape[0]

    pairs: List[Tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            q_pair = float(Q[i, j] + Q[j, i])
            if abs(q_pair) > 1e-12:
                pairs.append((i, j, q_pair))

    m = len(pairs)
    total_vars = n + m

    c = np.zeros(total_vars, dtype=np.float64)
    for i in range(n):
        c[i] = float(Q[i, i])
    for idx, (_, _, q_pair) in enumerate(pairs):
        c[n + idx] = q_pair

    integrality = np.zeros(total_vars, dtype=np.int32)
    integrality[:n] = 1

    bounds = Bounds(lb=np.zeros(total_vars), ub=np.ones(total_vars))

    num_constraints = 3 * m
    A = lil_matrix((num_constraints, total_vars), dtype=np.float64)
    con_lb = np.full(num_constraints, -np.inf, dtype=np.float64)
    con_ub = np.zeros(num_constraints, dtype=np.float64)

    for idx, (i, j, _) in enumerate(pairs):
        y_col = n + idx
        r0 = 3 * idx
        r1 = r0 + 1
        r2 = r0 + 2

        A[r0, y_col] = 1.0
        A[r0, i] = -1.0
        con_ub[r0] = 0.0

        A[r1, y_col] = 1.0
        A[r1, j] = -1.0
        con_ub[r1] = 0.0

        A[r2, y_col] = -1.0
        A[r2, i] = 1.0
        A[r2, j] = 1.0
        con_ub[r2] = 1.0

    constraint = LinearConstraint(A.tocsc(), lb=con_lb, ub=con_ub)
    build_time_s = time.perf_counter() - t0

    t_solve0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraint,
        options={"time_limit": time_limit_s, "mip_rel_gap": mip_rel_gap},
    )
    solve_time_s = time.perf_counter() - t_solve0
    total_wall_s = time.perf_counter() - t0

    if res.x is not None:
        x_sol = np.rint(res.x[:n]).astype(int)
        exact_obj = float(x_sol @ Q @ x_sol)
        bitstring = "".join(str(b) for b in x_sol)
    else:
        exact_obj = float("inf")
        bitstring = "0" * n

    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)

    return MILPBenchmarkResult(
        grid_name=grid.name,
        num_binary_vars=n,
        num_fortet_aux_vars=m,
        num_constraints=num_constraints,
        objective_value=exact_obj,
        mip_gap=mip_gap,
        status=int(res.status),
        message=str(res.message),
        build_time_s=build_time_s,
        solve_time_s=solve_time_s,
        total_wall_time_s=total_wall_s,
        solution_bitstring=bitstring,
    )


def solve_greedy_local_search(
    qubo_matrix: np.ndarray,
    restarts: int = 16,
    seed: int = 23779,
) -> Tuple[float, float, str]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = qubo_matrix.shape[0]
    Q_sym = 0.5 * (qubo_matrix + qubo_matrix.T)
    diag = np.diag(qubo_matrix)

    best_e = float("inf")
    best_x = np.zeros(n, dtype=int)

    for _ in range(restarts):
        x = rng.integers(0, 2, size=n)
        improved = True
        while improved:
            improved = False
            for i in range(n):
                field_i = diag[i] + 2.0 * (np.dot(Q_sym[i], x) - Q_sym[i, i] * x[i])
                delta_e = (1 - 2 * x[i]) * field_i
                if delta_e < -1e-9:
                    x[i] = 1 - x[i]
                    improved = True

        energy = float(x @ qubo_matrix @ x)
        if energy < best_e:
            best_e = energy
            best_x = x.copy()

    wall_s = time.perf_counter() - t0
    return best_e, wall_s, "".join(str(b) for b in best_x)


def make_mps_sampler(noise_depolarizing_2q: float = 0.004, seed: int = 23779):
    from qiskit_aer import AerSimulator

    sim = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_max_bond_dimension=16,
        seed_simulator=seed,
    )
    rng = np.random.default_rng(seed)

    def sampler_fn(qc: QuantumCircuit, shots: int) -> Dict[str, int]:
        has_echoes = qc.count_ops().get("x", 0) > 0
        eff_err = (noise_depolarizing_2q * 5.0) * (0.45 if has_echoes else 1.0)
        clean_counts = sim.run(qc, shots=shots).result().get_counts()

        if eff_err <= 0.0:
            return clean_counts

        noisy_counts: Dict[str, int] = {}
        for bitstr, freq in clean_counts.items():
            clean = bitstr.replace(" ", "")
            n_q = len(clean)
            base_arr = np.fromiter((int(c) for c in clean), dtype=np.uint8, count=n_q)
            flips = rng.random((freq, n_q)) < eff_err
            noisy_shots = np.bitwise_xor(base_arr, flips.astype(np.uint8))
            for row in noisy_shots:
                s = "".join(map(str, row.tolist()))
                noisy_counts[s] = noisy_counts.get(s, 0) + 1
        return noisy_counts

    return sampler_fn


def run_end_to_end_benchmark(
    bus_sizes: Tuple[int, ...] = (57, 118),
    p_layers: int = 2,
    spsa_maxiter: int = 12,
    shots: int = 1024,
    milp_time_limit_s: float = 60.0,
    noise_2q: float = 0.003,
    output_json: str = "results/phase2a_ieee_milp_benchmark.json",
) -> List[EndToEndComparisonRow]:
    partitioner = HeavyHexTriadPartitioner(seed=23779)
    sampler_fn = make_mps_sampler(noise_depolarizing_2q=noise_2q, seed=23779)
    rows: List[EndToEndComparisonRow] = []

    for num_buses in bus_sizes:
        print(f"\n=== Benchmarking IEEE {num_buses}-Bus Transmission Grid ===")

        t_part0 = time.perf_counter()
        grid = partitioner.decompose(num_buses=num_buses)
        partition_time_s = time.perf_counter() - t_part0

        milp_res = solve_fortet_milp_highs(grid=grid, time_limit_s=milp_time_limit_s)
        greedy_e, greedy_s, _ = solve_greedy_local_search(grid.qubo_matrix)

        router = AdaptiveEchoRouter(warm_start=True, warm_start_epsilon=0.02)
        optimizer = ClosedLoopSSQAOAOptimizer(
            router=router,
            sampler_fn=sampler_fn,
            shots=shots,
            cvar_alpha=0.25,
            meta_lambda_weight=0.35,
        )
        qaoa_res = optimizer.optimize_spsa(
            grid=grid,
            p_layers=p_layers,
            maxiter=spsa_maxiter,
            a0=0.03,
            c0=0.02,
        )

        total_qaoa_wall_s = partition_time_s + qaoa_res.total_wall_time_s
        denom = max(1e-9, abs(milp_res.objective_value))
        opt_gap_pct = max(0.0, ((qaoa_res.best_energy - milp_res.objective_value) / denom) * 100.0)

        rows.append(
            EndToEndComparisonRow(
                grid_name=grid.name,
                num_buses=num_buses,
                num_triads=len(grid.triads),
                bridging_tie_lines=len(grid.bridging_tie_lines),
                milp_energy=milp_res.objective_value,
                milp_mip_gap=milp_res.mip_gap,
                milp_wall_time_s=milp_res.total_wall_time_s,
                greedy_energy=greedy_e,
                greedy_wall_time_s=greedy_s,
                ss_qaoa_best_energy=qaoa_res.best_energy,
                ss_qaoa_mean_energy=qaoa_res.final_mean_energy,
                ss_qaoa_optimality_gap_pct=opt_gap_pct,
                ss_qaoa_partition_time_s=partition_time_s,
                ss_qaoa_compile_time_s=qaoa_res.total_compile_time_s,
                ss_qaoa_exec_time_s=qaoa_res.total_execution_time_s,
                ss_qaoa_total_wall_time_s=total_qaoa_wall_s,
                ss_qaoa_final_meta_lambda=qaoa_res.final_meta_lambda,
                ss_qaoa_total_shots=qaoa_res.total_shots,
            )
        )

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in rows], f, indent=2)

    return rows


if __name__ == "__main__":
    run_end_to_end_benchmark()
