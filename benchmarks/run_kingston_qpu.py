"""
Live IBM Quantum Heron r2 (ibm_kingston, 156Q) Execution & Audit Runner
Repository: 333universe/ss-qaoa-energy-grid-phase2
NSF Quantum+X Grand Research Challenge — Track A (Energy, Application #23779)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.providers import BackendV2
from qiskit.transpiler import PassManager

from benchmarks.benchmark_ieee_milp import (
    make_mps_sampler,
    solve_fortet_milp_highs,
    solve_greedy_local_search,
)
from ss_qaoa_phase2.adaptive_echo_router import (
    AdaptiveChiralEchoPass,
    AdaptiveEchoRouter,
    SEAM_INVARIANT_O,
    TRIPLE_ATTRACTOR_T,
)
from ss_qaoa_phase2.closed_loop_optimizer import ClosedLoopSSQAOAOptimizer
from ss_qaoa_phase2.ieee_partitioner import HeavyHexTriadPartitioner
from ss_qaoa_phase2.kingston_hardware import (
    KingstonHardwareConfig,
    KingstonQubitLayoutSelector,
)

@dataclass
class KingstonRunAuditRecord:
    """Complete hardware execution & scientific verification log for NSF reporting."""
    timestamp_utc: str
    backend_name: str
    dry_run: bool
    grid_name: str
    num_buses: int
    num_triads: int
    bridging_tie_lines: int
    pinned_physical_qubits: List[int]
    raw_total_gates: int
    raw_two_qubit_gates: int
    ss_qaoa_total_gates: int
    ss_qaoa_two_qubit_gates: int
    added_two_qubit_gates: int
    injected_chiral_echoes: int
    milp_exact_energy: float
    greedy_ls_energy: float
    ss_qaoa_best_energy: float
    ss_qaoa_mean_energy: float
    optimality_gap_vs_milp_pct: float
    final_meta_lambda: float
    simplex_E: float
    simplex_B: float
    simplex_C: float
    simplex_O: float
    shocked_triads_count: int
    total_shots: int
    total_wall_time_s: float
    ibm_job_ids: List[str]

def build_layout_pinned_sampler(
    backend: BackendV2,
    pinned_layout: List[int],
    config: KingstonHardwareConfig,
    job_id_log: List[str],
    dry_run: bool = True,
    batch_session=None,
):
    """
    Re-routes each SPSA circuit onto the low-TLS pinned_layout (preserving post-routing
    chiral echoes) and executes either on local MPS (dry_run=True) or inside an
    IBM Runtime Batch on ibm_kingston (dry_run=False).
    """
    if dry_run:
        mps_fn = make_mps_sampler(noise_depolarizing_2q=0.002, seed=23779)

        def dry_sampler_fn(qc: QuantumCircuit, shots: int) -> Dict[str, int]:
            # Verify circuit transpiles cleanly onto heavy-hex pinned layout
            isa_qc = transpile(
                qc,
                backend=backend,
                initial_layout=pinned_layout,
                optimization_level=config.optimization_level,
                seed_transpiler=config.seed_transpiler,
            )
            # Sample logical bitstrings on MPS (preserving exact bus ordering)
            return mps_fn(qc, shots)

        return dry_sampler_fn

    from qiskit_ibm_runtime import SamplerV2

    mode = batch_session if batch_session is not None else backend
    sampler = SamplerV2(mode=mode)
    sampler.options.dynamical_decoupling.enable = config.dynamical_decoupling_enable
    sampler.options.twirling.enable_gates = config.twirling_enable_gates
    sampler.options.twirling.enable_measure = config.twirling_enable_measure

    def live_sampler_fn(qc: QuantumCircuit, shots: int) -> Dict[str, int]:
        isa_qc = transpile(
            qc,
            backend=backend,
            initial_layout=pinned_layout,
            optimization_level=config.optimization_level,
            seed_transpiler=config.seed_transpiler,
        )
        job = sampler.run([(isa_qc,)], shots=shots)
        jid = job.job_id()
        job_id_log.append(jid)
        print(f"  [IBM Runtime Batch] Submitted Job ID: {jid} ({shots} shots)...", flush=True)
        pub_result = job.result()[0]
        creg_name = isa_qc.cregs[0].name if isa_qc.cregs else "c"
        bit_array = getattr(pub_result.data, creg_name)
        return bit_array.get_counts()

    return live_sampler_fn

def run_kingston_experiment(
    num_buses: int = 57,
    p_layers: int = 1,
    spsa_maxiter: int = 4,
    shots: int = 2048,
    warm_start: bool = True,
    dry_run: bool = True,
    ibm_token: Optional[str] = None,
    ibm_instance: Optional[str] = None,
    output_dir: str = "results",
) -> KingstonRunAuditRecord:
    """
    Executes end-to-end IEEE 57-bus or 118-bus SS-QAOA on ibm_kingston (or offline
    heavy-hex proxy when dry_run=True) with low-TLS qubit pinning and Batch execution.
    """
    t_start = time.perf_counter()
    job_ids: List[str] = []

    partitioner = HeavyHexTriadPartitioner(seed=23779)
    grid = partitioner.decompose(num_buses=num_buses)
    milp_res = solve_fortet_milp_highs(grid, time_limit_s=10.0)
    greedy_e, _, _ = solve_greedy_local_search(grid.qubo_matrix)

    if not dry_run:
        from qiskit_ibm_runtime import Batch, QiskitRuntimeService

        service_kwargs = {}
        token = ibm_token or os.environ.get("IBM_QUANTUM_TOKEN")
        if token:
            service_kwargs["channel"] = "ibm_quantum"
            service_kwargs["token"] = token
        if ibm_instance:
            service_kwargs["instance"] = ibm_instance

        service = QiskitRuntimeService(**service_kwargs)
        backend = service.backend("ibm_kingston")
        backend_label = "ibm_kingston"
        batch_ctx = Batch(backend=backend)
    else:
        from qiskit.providers.fake_provider import GenericBackendV2
        from qiskit.transpiler import CouplingMap

        cmap = CouplingMap.from_heavy_hex(9)
        backend = GenericBackendV2(
            num_qubits=cmap.size(),
            coupling_map=cmap,
            basis_gates=["cz", "id", "rz", "sx", "x"],
            seed=23779,
        )
        backend_label = "ibm_kingston_dry_run_proxy"
        batch_ctx = nullcontext(None)

    layout_selector = KingstonQubitLayoutSelector(backend=backend)
    pinned_layout = layout_selector.select_initial_layout(grid)
    print(f"[{backend_label}] Pinned {num_buses} logical buses onto low-TLS physical qubits: {pinned_layout[:8]}...")

    router = AdaptiveEchoRouter(
        theta=TRIPLE_ATTRACTOR_T,
        warm_start=warm_start,
        warm_start_epsilon=0.02,
    )
    init_angles = np.array([0.04, 0.08]) if warm_start else np.array([0.35, 0.50])
    raw_ansatz = router.build_qaoa_ansatz(
        grid,
        gammas=init_angles[:p_layers],
        betas=init_angles[p_layers:],
    )
    routed_base = transpile(
        raw_ansatz,
        backend=backend,
        initial_layout=pinned_layout,
        optimization_level=1,
        seed_transpiler=23779,
    )
    echo_pass = AdaptiveChiralEchoPass(
        triads=grid.triads,
        triad_echo_intervals=router.compute_echo_allocation(grid),
        theta=TRIPLE_ATTRACTOR_T,
    )
    routed_ss = PassManager([echo_pass]).run(routed_base)

    ops_raw = routed_base.count_ops()
    ops_ss = routed_ss.count_ops()
    cz_raw = sum(ops_raw.get(g, 0) for g in ("cz", "rzz", "cx", "ecr"))
    cz_ss = sum(ops_ss.get(g, 0) for g in ("cz", "rzz", "cx", "ecr"))
    tot_raw = sum(ops_raw.values()) - ops_raw.get("measure", 0) - ops_raw.get("barrier", 0)
    tot_ss = sum(ops_ss.values()) - ops_ss.get("measure", 0) - ops_ss.get("barrier", 0)
    added_2q = cz_ss - cz_raw
    assert added_2q == 0, f"Hardware gate invariant failed: added {added_2q} 2Q gates!"

    print(
        f"[Pre-Flight Audit] Total Gates: {tot_raw} -> {tot_ss} | "
        f"2Q (CZ) Gates: {cz_raw} -> {cz_ss} (Added 2Q: {added_2q}) | "
        f"Chiral Echoes (T=πφ/3): {echo_pass.injected_echo_count}"
    )

    hw_cfg = KingstonHardwareConfig(backend_name="ibm_kingston", shots=shots)
    if dry_run:
        job_ids.append("DRY-RUN-LOCAL-MPS")

    with batch_ctx as batch_session:
        sampler_fn = build_layout_pinned_sampler(
            backend=backend,
            pinned_layout=pinned_layout,
            config=hw_cfg,
            job_id_log=job_ids,
            dry_run=dry_run,
            batch_session=batch_session,
        )
        optimizer = ClosedLoopSSQAOAOptimizer(
            router=router,
            sampler_fn=sampler_fn,
            shots=shots,
            cvar_alpha=0.25,
            meta_lambda_weight=0.35,
        )
        opt_res = optimizer.optimize_spsa(
            grid=grid,
            p_layers=p_layers,
            maxiter=spsa_maxiter,
            a0=0.03 if warm_start else 0.18,
            c0=0.02 if warm_start else 0.12,
            init_params=init_angles,
        )

    total_wall_s = time.perf_counter() - t_start
    last_log = opt_res.history[-1]
    opt_gap_pct = max(
        0.0,
        ((opt_res.best_energy - milp_res.objective_value) / abs(milp_res.objective_value)) * 100.0,
    )

    record = KingstonRunAuditRecord(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        backend_name=backend_label,
        dry_run=dry_run,
        grid_name=grid.name,
        num_buses=num_buses,
        num_triads=len(grid.triads),
        bridging_tie_lines=len(grid.bridging_tie_lines),
        pinned_physical_qubits=pinned_layout,
        raw_total_gates=tot_raw,
        raw_two_qubit_gates=cz_raw,
        ss_qaoa_total_gates=tot_ss,
        ss_qaoa_two_qubit_gates=cz_ss,
        added_two_qubit_gates=added_2q,
        injected_chiral_echoes=echo_pass.injected_echo_count,
        milp_exact_energy=milp_res.objective_value,
        greedy_ls_energy=greedy_e,
        ss_qaoa_best_energy=opt_res.best_energy,
        ss_qaoa_mean_energy=opt_res.final_mean_energy,
        optimality_gap_vs_milp_pct=opt_gap_pct,
        final_meta_lambda=opt_res.final_meta_lambda,
        simplex_E=last_log.mean_E,
        simplex_B=last_log.mean_B,
        simplex_C=last_log.mean_C,
        simplex_O=SEAM_INVARIANT_O,
        shocked_triads_count=last_log.shocked_triads,
        total_shots=opt_res.total_shots,
        total_wall_time_s=total_wall_s,
        ibm_job_ids=job_ids,
    )

    out_path = Path(output_dir) / f"kingston_ieee{num_buses}_{'dryrun' if dry_run else 'live'}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(record), f, indent=2)

    print(f"\n=== Completed {grid.name} ({backend_label}) ===")
    print(f"Fortet MILP: {milp_res.objective_value:.4f} | Greedy LS: {greedy_e:.4f} | SS-QAOA Best: {opt_res.best_energy:.4f} (Gap: {opt_gap_pct:.2f}%)")
    print(f"Simplex (E, B, C, O): ({last_log.mean_E:.4f}, {last_log.mean_B:.4f}, {last_log.mean_C:.4f}, {SEAM_INVARIANT_O:.4f}) | Meta-Λ: {opt_res.final_meta_lambda:.4f}")
    print(f"IBM Job IDs: {job_ids}")
    print(f"Saved audit log to: {out_path}")

    return record

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run IEEE 57/118 SS-QAOA on ibm_kingston")
    parser.add_argument("--buses", type=int, default=57, choices=[57, 118], help="IEEE bus count (57 or 118)")
    parser.add_argument("--maxiter", type=int, default=4, help="SPSA iterations (each iter uses 2 circuits)")
    parser.add_argument("--shots", type=int, default=2048, help="Shots per circuit")
    parser.add_argument("--live", action="store_true", help="Submit to live ibm_kingston QPU (default: dry run)")
    args = parser.parse_args()

    run_kingston_experiment(
        num_buses=args.buses,
        spsa_maxiter=args.maxiter,
        shots=args.shots,
        dry_run=not args.live,
    )
