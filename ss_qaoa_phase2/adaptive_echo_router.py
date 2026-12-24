"""
Adaptive Meta-λ-Guided Chiral Echo Compiler & Tie-Line Router (with Fortet LP Warm-Start)
Repository: 333universe/ss-qaoa-energy-grid-phase2
NSF Quantum+X Grand Research Challenge — Track A (Energy, #23779)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RZGate, XGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.providers import BackendV2
from qiskit.transpiler import PassManager, TransformationPass
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ss_qaoa_phase2.ieee_partitioner import MicrogridTriad, PartitionedGrid

PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
TRIPLE_ATTRACTOR_T: float = math.pi * PHI / 3.0
SEAM_INVARIANT_O: float = 0.0001


@dataclass
class TriadSimplexState:
    triad_id: int
    buses: Tuple[int, ...]
    E: float
    B: float
    C: float
    O: float = SEAM_INVARIANT_O
    local_lambda: float = 0.0
    in_shock: bool = False


@dataclass
class GridSimplexTelemetry:
    triad_states: List[TriadSimplexState]
    meta_lambda: float
    mean_E: float
    mean_B: float
    mean_C: float
    shocked_triad_ids: List[int]


@dataclass
class EchoCompilationReport:
    compiled_circuit: QuantumCircuit
    compile_time_ms: float
    total_gates: int
    two_qubit_gates: int
    injected_chiral_echoes: int
    triad_echo_intervals: Dict[int, int]
    meta_lambda_snapshot: float


def compute_fortet_lp_warm_start(
    grid: PartitionedGrid,
    epsilon: float = 0.02,
) -> np.ndarray:
    """
    Solves the continuous LP relaxation of the Fortet-linearized QUBO via HiGHS
    followed by a 1-flip coordinate polish (<5 ms), returning regularized switching
    probabilities c_i* in [epsilon, 1 - epsilon] for Warm-Start SS-QAOA.
    """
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
    bounds = Bounds(lb=np.zeros(total_vars), ub=np.ones(total_vars))

    num_constraints = 3 * m
    A = lil_matrix((num_constraints, total_vars), dtype=np.float64)
    con_lb = np.full(num_constraints, -np.inf, dtype=np.float64)
    con_ub = np.zeros(num_constraints, dtype=np.float64)

    for idx, (i, j, _) in enumerate(pairs):
        y_col = n + idx
        r0 = 3 * idx
        A[r0, y_col], A[r0, i], con_ub[r0] = 1.0, -1.0, 0.0
        A[r0 + 1, y_col], A[r0 + 1, j], con_ub[r0 + 1] = 1.0, -1.0, 0.0
        A[r0 + 2, y_col], A[r0 + 2, i], A[r0 + 2, j], con_ub[r0 + 2] = -1.0, 1.0, 1.0, 1.0

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(A.tocsc(), lb=con_lb, ub=con_ub),
    )

    x_init = np.rint(res.x[:n]).astype(int) if res.x is not None else np.zeros(n, dtype=int)
    Q_sym = 0.5 * (Q + Q.T)
    diag = np.diag(Q)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            field_i = diag[i] + 2.0 * (np.dot(Q_sym[i], x_init) - Q_sym[i, i] * x_init[i])
            if (1 - 2 * x_init[i]) * field_i < -1e-9:
                x_init[i] = 1 - x_init[i]
                improved = True

    return np.where(x_init == 1, 1.0 - epsilon, epsilon)


def compute_triad_simplex_telemetry(
    counts: Dict[str, int],
    grid: PartitionedGrid,
    reference_E: float = 1.0 / 3.0,
    shock_threshold: float = 0.12,
) -> GridSimplexTelemetry:
    total_shots = sum(counts.values())
    if total_shots == 0:
        raise ValueError("Measurement counts dictionary is empty.")

    n_qubits = grid.graph.number_of_nodes()
    scalable_mass = 1.0 - SEAM_INVARIANT_O

    triad_states: List[TriadSimplexState] = []
    shocked_ids: List[int] = []

    for triad in grid.triads:
        k = len(triad.buses)
        local_hist: Dict[Tuple[int, ...], int] = {}
        congested_violations = 0.0

        for bitstring, freq in counts.items():
            clean_bits = bitstring.replace(" ", "").zfill(n_qubits)
            q_bits = clean_bits[::-1]

            sub_state = tuple(int(q_bits[b]) for b in triad.buses)
            local_hist[sub_state] = local_hist.get(sub_state, 0) + freq

            for b in triad.buses:
                for nbr in grid.graph.neighbors(b):
                    edge_data = grid.graph.edges[b, nbr]
                    if edge_data.get("frustrated", False) and int(q_bits[b]) == int(q_bits[nbr]):
                        congested_violations += freq * abs(edge_data.get("weight", 1.0))

        w_sector_shots = sum(freq for state, freq in local_hist.items() if sum(state) == 1)
        raw_E = w_sector_shots / total_shots

        max_incident = max(1.0, float(len(triad.internal_edges) + triad.boundary_tie_degree) * total_shots)
        raw_B = min(1.0, congested_violations / max_incident)

        max_entropy = max(1e-9, float(k) * math.log(2.0))
        entropy = 0.0
        for freq in local_hist.values():
            p = freq / total_shots
            if p > 0.0:
                entropy -= p * math.log(p)
        raw_C = min(1.0, entropy / max_entropy)

        norm = raw_E + raw_B + raw_C
        if norm <= 1e-12:
            E = B = C = scalable_mass / 3.0
        else:
            E = scalable_mass * (raw_E / norm)
            B = scalable_mass * (raw_B / norm)
            C = scalable_mass * (raw_C / norm)

        local_lambda = math.sqrt(
            (E - reference_E) ** 2 + (B - (scalable_mass - reference_E) / 2.0) ** 2
        )
        in_shock = local_lambda > shock_threshold
        if in_shock:
            shocked_ids.append(triad.triad_id)

        triad_states.append(
            TriadSimplexState(
                triad_id=triad.triad_id,
                buses=triad.buses,
                E=E,
                B=B,
                C=C,
                O=SEAM_INVARIANT_O,
                local_lambda=local_lambda,
                in_shock=in_shock,
            )
        )

    E_vals = np.array([s.E for s in triad_states], dtype=np.float64)
    B_vals = np.array([s.B for s in triad_states], dtype=np.float64)
    C_vals = np.array([s.C for s in triad_states], dtype=np.float64)

    meta_lambda = float(np.sqrt(np.var(E_vals) + np.var(B_vals) + np.var(C_vals)))

    return GridSimplexTelemetry(
        triad_states=triad_states,
        meta_lambda=meta_lambda,
        mean_E=float(np.mean(E_vals)),
        mean_B=float(np.mean(B_vals)),
        mean_C=float(np.mean(C_vals)),
        shocked_triad_ids=shocked_ids,
    )


class AdaptiveChiralEchoPass(TransformationPass):
    """
    Rebuilds the routed DAG in a single topological pass, injecting chiral
    phase-twisted echoes X -> Rz(T) -> X -> Rz(-T) (T = πφ/3) after active
    2Q entangling gates according to each triad's Meta-λ cadence (0 added 2Q gates).
    """

    def __init__(
        self,
        triads: Sequence[MicrogridTriad],
        triad_echo_intervals: Dict[int, int],
        theta: float = TRIPLE_ATTRACTOR_T,
    ) -> None:
        super().__init__()
        self.triads = list(triads)
        self.triad_echo_intervals = dict(triad_echo_intervals)
        self.theta = float(theta)
        self.injected_echo_count = 0

        self.qubit_to_triad: Dict[int, int] = {}
        for t in self.triads:
            for b in t.buses:
                self.qubit_to_triad[b] = t.triad_id

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        self.injected_echo_count = 0
        two_qubit_ops = {"cz", "rzz", "cx", "ecr"}

        if not any(c > 0 for c in self.triad_echo_intervals.values()):
            return dag

        new_dag = dag.copy_empty_like()
        qubit_2q_counter: Dict[int, int] = {}

        for node in dag.topological_op_nodes():
            new_dag.apply_operation_back(node.op, node.qargs, node.cargs)

            if node.name in two_qubit_ops and len(node.qargs) == 2:
                for qarg in node.qargs:
                    q_idx = dag.find_bit(qarg).index
                    t_id = self.qubit_to_triad.get(q_idx)
                    if t_id is None:
                        continue

                    cadence = self.triad_echo_intervals.get(t_id, 0)
                    if cadence <= 0:
                        continue

                    count = qubit_2q_counter.get(q_idx, 0) + 1
                    qubit_2q_counter[q_idx] = count

                    if count % cadence == 0:
                        new_dag.apply_operation_back(XGate(), (qarg,), ())
                        new_dag.apply_operation_back(RZGate(self.theta), (qarg,), ())
                        new_dag.apply_operation_back(XGate(), (qarg,), ())
                        new_dag.apply_operation_back(RZGate(-self.theta), (qarg,), ())
                        self.injected_echo_count += 1

        return new_dag


class AdaptiveEchoRouter:
    """
    Compiles Cold-Start or Fortet LP Warm-Start SS-QAOA circuits for heavy-hex
    backends (ibm_kingston), dynamically allocating chiral echo density to congested
    tie-lines and high-Meta-λ triads.
    """

    def __init__(
        self,
        theta: float = TRIPLE_ATTRACTOR_T,
        high_drift_threshold: float = 0.14,
        moderate_drift_threshold: float = 0.06,
        warm_start: bool = False,
        warm_start_epsilon: float = 0.02,
        use_seam_engine_if_available: bool = False,
    ) -> None:
        self.theta = theta
        self.high_drift_threshold = high_drift_threshold
        self.moderate_drift_threshold = moderate_drift_threshold
        self.warm_start = warm_start
        self.warm_start_epsilon = warm_start_epsilon
        self.use_seam_engine_if_available = use_seam_engine_if_available
        self._cached_lp_probs: Dict[str, np.ndarray] = {}

    def _get_warm_start_angles(self, grid: PartitionedGrid) -> np.ndarray:
        if grid.name not in self._cached_lp_probs:
            self._cached_lp_probs[grid.name] = compute_fortet_lp_warm_start(
                grid=grid, epsilon=self.warm_start_epsilon
            )
        c_star = self._cached_lp_probs[grid.name]
        return 2.0 * np.arcsin(np.sqrt(c_star))

    def compute_echo_allocation(
        self,
        grid: PartitionedGrid,
        telemetry: Optional[GridSimplexTelemetry] = None,
    ) -> Dict[int, int]:
        allocation: Dict[int, int] = {}

        if telemetry is None:
            for triad in grid.triads:
                if len(triad.congested_internal_edges) > 0 or triad.boundary_tie_degree >= 4:
                    allocation[triad.triad_id] = 1
                elif triad.boundary_tie_degree >= 2:
                    allocation[triad.triad_id] = 2
                else:
                    allocation[triad.triad_id] = 0
            return allocation

        global_boost = 1.25 if telemetry.meta_lambda > 0.10 else 1.0
        for state in telemetry.triad_states:
            triad = grid.triads[state.triad_id]
            tie_factor = 1.0 + 0.1 * triad.boundary_tie_degree
            effective_drift = state.local_lambda * global_boost * tie_factor

            if state.in_shock or effective_drift >= self.high_drift_threshold:
                allocation[state.triad_id] = 1
            elif effective_drift >= self.moderate_drift_threshold:
                allocation[state.triad_id] = 2
            else:
                allocation[state.triad_id] = 0

        return allocation

    def build_qaoa_ansatz(
        self,
        grid: PartitionedGrid,
        gammas: Sequence[float],
        betas: Sequence[float],
    ) -> QuantumCircuit:
        if len(gammas) != len(betas):
            raise ValueError("gammas and betas must have identical QAOA depth p.")

        n = grid.graph.number_of_nodes()
        qc = QuantumCircuit(n, n)

        if self.warm_start:
            ws_thetas = self._get_warm_start_angles(grid)
            for i in range(n):
                qc.ry(float(ws_thetas[i]), i)
        else:
            ws_thetas = None
            qc.h(range(n))

        for gamma, beta in zip(gammas, betas):
            for i in range(n):
                if abs(grid.ising_h[i]) > 1e-12:
                    qc.rz(2.0 * float(gamma) * float(grid.ising_h[i]), i)

            for layer in grid.active_entangling_layers:
                for u, v in layer:
                    j_uv = grid.ising_J.get((u, v), grid.ising_J.get((v, u), 0.0))
                    if abs(j_uv) > 1e-12:
                        qc.rzz(2.0 * float(gamma) * float(j_uv), u, v)

            if self.warm_start and ws_thetas is not None:
                for i in range(n):
                    th = float(ws_thetas[i])
                    qc.ry(-th, i)
                    qc.rz(2.0 * float(beta), i)
                    qc.ry(th, i)
            else:
                for i in range(n):
                    qc.rx(2.0 * float(beta), i)

        qc.measure(range(n), range(n))
        return qc

    def compile_adaptive_circuit(
        self,
        grid: PartitionedGrid,
        gammas: Sequence[float],
        betas: Sequence[float],
        telemetry: Optional[GridSimplexTelemetry] = None,
        backend: Optional[BackendV2] = None,
        optimization_level: int = 1,
    ) -> EchoCompilationReport:
        t0 = time.perf_counter()
        raw_qc = self.build_qaoa_ansatz(grid, gammas, betas)
        echo_allocation = self.compute_echo_allocation(grid, telemetry)

        if backend is not None:
            routed_qc = transpile(
                raw_qc,
                backend=backend,
                optimization_level=optimization_level,
                seed_transpiler=23779,
            )
        else:
            routed_qc = transpile(
                raw_qc,
                basis_gates=["cz", "rz", "sx", "x"],
                optimization_level=optimization_level,
                seed_transpiler=23779,
            )

        injected_count = 0
        if self.use_seam_engine_if_available:
            try:
                from topological_seam_engine import SeamCoherenceStabilizerPass

                pm = PassManager([SeamCoherenceStabilizerPass(triad_size=3, echo_interval=1)])
                final_qc = pm.run(routed_qc)
            except ImportError:
                echo_pass = AdaptiveChiralEchoPass(
                    triads=grid.triads,
                    triad_echo_intervals=echo_allocation,
                    theta=self.theta,
                )
                final_qc = PassManager([echo_pass]).run(routed_qc)
                injected_count = echo_pass.injected_echo_count
        else:
            echo_pass = AdaptiveChiralEchoPass(
                triads=grid.triads,
                triad_echo_intervals=echo_allocation,
                theta=self.theta,
            )
            final_qc = PassManager([echo_pass]).run(routed_qc)
            injected_count = echo_pass.injected_echo_count

        compile_ms = (time.perf_counter() - t0) * 1000.0
        ops = final_qc.count_ops()
        two_q = sum(ops.get(g, 0) for g in ("cz", "rzz", "cx", "ecr"))
        total_g = sum(ops.values()) - ops.get("measure", 0) - ops.get("barrier", 0)

        return EchoCompilationReport(
            compiled_circuit=final_qc,
            compile_time_ms=compile_ms,
            total_gates=total_g,
            two_qubit_gates=two_q,
            injected_chiral_echoes=injected_count,
            triad_echo_intervals=echo_allocation,
            meta_lambda_snapshot=telemetry.meta_lambda if telemetry else -1.0,
        )
