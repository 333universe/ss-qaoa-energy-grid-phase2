"""
IBM Kingston (Heron r2, 156Q) Low-TLS Heavy-Hex Layout Pinning & SamplerV2 Runner
Repository: 333universe/ss-qaoa-energy-grid-phase2
NSF Quantum+X Grand Research Challenge — Track A (Energy, #23779)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import networkx as nx
from qiskit import QuantumCircuit, transpile
from qiskit.providers import BackendV2
from qiskit.transpiler import PassManager

from ss_qaoa_phase2.adaptive_echo_router import (
    AdaptiveChiralEchoPass,
    AdaptiveEchoRouter,
    EchoCompilationReport,
    GridSimplexTelemetry,
    TRIPLE_ATTRACTOR_T,
)
from ss_qaoa_phase2.ieee_partitioner import PartitionedGrid

@dataclass
class KingstonHardwareConfig:
    """Runtime execution configuration for IBM Quantum Heron r2 (ibm_kingston)."""
    backend_name: str = "ibm_kingston"
    shots: int = 2048
    optimization_level: int = 1
    seed_transpiler: int = 23779
    dynamical_decoupling_enable: bool = False  # Disabled by default; AdaptiveChiralEchoPass handles active layers
    twirling_enable_gates: bool = True         # Pauli twirling on 2Q CZ gates
    twirling_enable_measure: bool = True       # TREX readout error mitigation

class KingstonQubitLayoutSelector:
    """
    Selects a contiguous low-TLS / low-CZ-error heavy-hex subgraph on ibm_kingston
    (156 qubits) and pins high-congestion bridging tie-lines onto the highest-fidelity
    physical couplers before post-routing chiral echo injection.
    """

    def __init__(self, backend: BackendV2) -> None:
        self.backend = backend

    def _score_physical_qubits_and_edges(
        self,
    ) -> Tuple[Dict[int, float], Dict[Tuple[int, int], float]]:
        """Extracts per-qubit readout error and per-edge 2Q (CZ) error from BackendV2 Target."""
        n_phys = self.backend.num_qubits
        qubit_penalty = {q: 0.01 for q in range(n_phys)}
        edge_penalty: Dict[Tuple[int, int], float] = {}

        target = getattr(self.backend, "target", None)
        if target is not None:
            # Readout error penalty
            if "measure" in target.operation_names:
                for qargs, props in target["measure"].items():
                    if props is not None and props.error is not None:
                        qubit_penalty[qargs[0]] = float(props.error)

            # 2Q gate error penalty (CZ on Heron r2)
            for gate_name in ("cz", "ecr", "cx"):
                if gate_name in target.operation_names:
                    for qargs, props in target[gate_name].items():
                        if len(qargs) == 2:
                            err = float(props.error) if (props is not None and props.error is not None) else 0.005
                            edge_penalty[(qargs[0], qargs[1])] = err
                    break

        if not edge_penalty and getattr(self.backend, "coupling_map", None) is not None:
            for u, v in self.backend.coupling_map.get_edges():
                edge_penalty[(u, v)] = 0.005

        return qubit_penalty, edge_penalty

    def select_initial_layout(self, grid: PartitionedGrid) -> List[int]:
        """
        Greedily grows a connected N-qubit physical heavy-hex patch starting from the
        lowest-error physical coupler, assigning logical buses ordered by bridging
        tie-line congestion weight to the lowest-error physical qubits.
        """
        n_logical = grid.graph.number_of_nodes()
        n_phys = self.backend.num_qubits
        if n_logical > n_phys:
            raise ValueError(f"Grid requires {n_logical} qubits, but backend only has {n_phys}.")

        q_pen, e_pen = self._score_physical_qubits_and_edges()

        # Build physical adjacency graph weighted by fidelity
        phys_graph = nx.Graph()
        phys_graph.add_nodes_from(range(n_phys))
        for (u, v), err in e_pen.items():
            # Penalize high-error / TLS-degraded couplers
            score = 1.0 / max(1e-5, err + 0.5 * (q_pen.get(u, 0.01) + q_pen.get(v, 0.01)))
            if phys_graph.has_edge(u, v):
                phys_graph[u][v]["fidelity_score"] = max(phys_graph[u][v]["fidelity_score"], score)
            else:
                phys_graph.add_edge(u, v, fidelity_score=score)

        # Start from the highest-fidelity physical qubit
        best_seed = min(range(n_phys), key=lambda q: q_pen.get(q, 0.01))
        selected_phys: List[int] = [best_seed]
        selected_set = {best_seed}

        while len(selected_phys) < n_logical:
            frontier_scores: Dict[int, float] = {}
            for pq in selected_phys:
                for nbr in phys_graph.neighbors(pq):
                    if nbr not in selected_set:
                        edge_sc = phys_graph[pq][nbr].get("fidelity_score", 1.0)
                        node_sc = 1.0 / max(1e-4, q_pen.get(nbr, 0.01))
                        frontier_scores[nbr] = frontier_scores.get(nbr, 0.0) + edge_sc + 0.25 * node_sc

            if not frontier_scores:
                # Fallback if backend coupling graph has disconnected components
                remaining = [q for q in range(n_phys) if q not in selected_set]
                next_q = min(remaining, key=lambda q: q_pen.get(q, 0.01))
            else:
                next_q = max(frontier_scores.items(), key=lambda kv: kv[1])[0]

            selected_phys.append(next_q)
            selected_set.add(next_q)

        # Rank physical qubits inside the selected patch by lowest error
        selected_phys.sort(key=lambda q: q_pen.get(q, 0.01))

        # Rank logical buses by incident frustrated/tie-line weight descending
        logical_importance: List[Tuple[int, float]] = []
        for bus in range(n_logical):
            triad_id = grid.bus_to_triad[bus]
            tie_deg = grid.triads[triad_id].boundary_tie_degree
            incident_w = sum(
                abs(grid.graph.edges[bus, nbr].get("weight", 1.0))
                for nbr in grid.graph.neighbors(bus)
            )
            logical_importance.append((bus, incident_w + 0.5 * tie_deg))

        logical_importance.sort(key=lambda kv: kv[1], reverse=True)

        # Map logical bus i -> physical qubit initial_layout[i]
        initial_layout = [0] * n_logical
        for rank_idx, (logical_bus, _) in enumerate(logical_importance):
            initial_layout[logical_bus] = selected_phys[rank_idx]

        return initial_layout

def build_kingston_sampler_fn(
    backend: BackendV2,
    config: Optional[KingstonHardwareConfig] = None,
) -> Callable[[QuantumCircuit, int], Dict[str, int]]:
    """
    Returns a sampler_fn(qc, shots) compatible with ClosedLoopSSQAOAOptimizer
    using qiskit_ibm_runtime.SamplerV2 with Pauli twirling and TREX readout mitigation.
    """
    from qiskit_ibm_runtime import SamplerV2

    cfg = config or KingstonHardwareConfig()
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = cfg.dynamical_decoupling_enable
    sampler.options.twirling.enable_gates = cfg.twirling_enable_gates
    sampler.options.twirling.enable_measure = cfg.twirling_enable_measure

    def sampler_fn(qc: QuantumCircuit, shots: int) -> Dict[str, int]:
        job = sampler.run([(qc,)], shots=shots)
        pub_result = job.result()[0]
        # Extract classical register counts from SamplerV2 DataBin
        creg_name = qc.cregs[0].name if qc.cregs else "c"
        bit_array = getattr(pub_result.data, creg_name)
        return bit_array.get_counts()

    return sampler_fn
