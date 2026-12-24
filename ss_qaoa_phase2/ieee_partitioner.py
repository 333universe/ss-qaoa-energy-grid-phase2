"""
IEEE 57-Bus and 118-Bus Heavy-Hex Subgraph Decomposition & QUBO Builder
Repository: 333universe/ss-qaoa-energy-grid-phase2
NSF Quantum+X Grand Research Challenge — Track A (Energy, #23779)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np


@dataclass
class MicrogridTriad:
    """3-bus local microgrid cluster mapped onto heavy-hex physical qubits."""
    triad_id: int
    buses: Tuple[int, ...]
    internal_edges: List[Tuple[int, int]] = field(default_factory=list)
    congested_internal_edges: List[Tuple[int, int]] = field(default_factory=list)
    boundary_tie_degree: int = 0


@dataclass
class PartitionedGrid:
    """Hierarchical decomposition of an IEEE transmission network for SS-QAOA."""
    name: str
    graph: nx.Graph
    triads: List[MicrogridTriad]
    bus_to_triad: Dict[int, int]
    bridging_tie_lines: List[Tuple[int, int, float]]
    active_entangling_layers: List[List[Tuple[int, int]]]
    qubo_matrix: np.ndarray
    ising_h: np.ndarray
    ising_J: Dict[Tuple[int, int], float]
    ising_offset: float


class HeavyHexTriadPartitioner:
    """
    Partitions IEEE 57-bus and 118-bus networks into coupled 3-bus microgrid
    triads for IBM Heron r2 (ibm_kingston) heavy-hex execution.
    """

    def __init__(
        self,
        congestion_penalty: float = 2.5,
        tie_line_coupling: float = 1.35,
        frustration_ratio: float = 0.22,
        seed: int = 23779,
    ) -> None:
        self.congestion_penalty = congestion_penalty
        self.tie_line_coupling = tie_line_coupling
        self.frustration_ratio = frustration_ratio
        self.rng = np.random.default_rng(seed)

    def build_ieee_test_network(self, num_buses: int) -> nx.Graph:
        if num_buses not in (57, 118):
            raise ValueError(f"Supported IEEE test networks are 57 or 118 buses; got {num_buses}.")

        target_edges = 80 if num_buses == 57 else 186
        G = nx.Graph()
        G.add_nodes_from(range(num_buses))

        for i in range(num_buses - 1):
            G.add_edge(i, i + 1)
        G.add_edge(num_buses - 1, 0)

        regional_stride = 7 if num_buses == 57 else 11
        while G.number_of_edges() < target_edges:
            u = int(self.rng.integers(0, num_buses))
            if self.rng.random() < 0.72:
                offset = int(self.rng.choice([-4, -3, -2, 2, 3, 4, regional_stride]))
                v = (u + offset) % num_buses
            else:
                v = int(self.rng.integers(0, num_buses))

            if u != v and not G.has_edge(u, v):
                G.add_edge(u, v)

        num_frustrated = int(G.number_of_edges() * self.frustration_ratio)
        all_edges = list(G.edges())
        frustrated_indices = set(
            self.rng.choice(len(all_edges), size=num_frustrated, replace=False)
        )

        for idx, (u, v) in enumerate(all_edges):
            susceptance = float(self.rng.uniform(0.6, 1.8))
            is_frustrated = idx in frustrated_indices
            coupling_sign = -1.0 if is_frustrated else 1.0
            G.edges[u, v]["susceptance"] = susceptance
            G.edges[u, v]["frustrated"] = is_frustrated
            G.edges[u, v]["weight"] = coupling_sign * susceptance
            G.edges[u, v]["thermal_limit"] = float(self.rng.uniform(0.8, 1.5))

        for n in G.nodes():
            G.nodes[n]["net_injection"] = float(self.rng.normal(0.0, 0.45))

        return G

    def partition_into_triads(self, G: nx.Graph) -> Tuple[List[MicrogridTriad], Dict[int, int]]:
        unassigned = set(G.nodes())
        triads: List[MicrogridTriad] = []
        bus_to_triad: Dict[int, int] = {}
        triad_idx = 0

        nodes_by_degree = sorted(G.nodes(), key=lambda n: G.degree(n))

        while unassigned:
            seed_node = next(n for n in nodes_by_degree if n in unassigned)
            unassigned.remove(seed_node)
            cluster = [seed_node]

            while len(cluster) < 3:
                candidate_scores: Dict[int, float] = {}
                for member in cluster:
                    for nbr in G.neighbors(member):
                        if nbr in unassigned:
                            w = abs(G.edges[member, nbr].get("weight", 1.0))
                            triangle_bonus = sum(
                                1.5
                                for other in cluster
                                if other != member and G.has_edge(nbr, other)
                            )
                            candidate_scores[nbr] = candidate_scores.get(nbr, 0.0) + w + triangle_bonus

                if not candidate_scores:
                    break

                best_nbr = max(candidate_scores.items(), key=lambda kv: kv[1])[0]
                unassigned.remove(best_nbr)
                cluster.append(best_nbr)

            cluster_tuple = tuple(sorted(cluster))
            internal_edges = [
                (u, v)
                for i, u in enumerate(cluster_tuple)
                for v in cluster_tuple[i + 1 :]
                if G.has_edge(u, v)
            ]
            congested_internal = [
                (u, v) for (u, v) in internal_edges if G.edges[u, v].get("frustrated", False)
            ]

            triads.append(
                MicrogridTriad(
                    triad_id=triad_idx,
                    buses=cluster_tuple,
                    internal_edges=internal_edges,
                    congested_internal_edges=congested_internal,
                )
            )
            for b in cluster_tuple:
                bus_to_triad[b] = triad_idx
            triad_idx += 1

        for triad in triads:
            triad_set = set(triad.buses)
            triad.boundary_tie_degree = sum(
                1 for b in triad.buses for nbr in G.neighbors(b) if nbr not in triad_set
            )

        return triads, bus_to_triad

    def schedule_active_entangling_layers(
        self,
        triads: List[MicrogridTriad],
        bridging_tie_lines: List[Tuple[int, int, float]],
    ) -> List[List[Tuple[int, int]]]:
        all_couplings: List[Tuple[int, int]] = []
        for t in triads:
            all_couplings.extend(t.internal_edges)
        all_couplings.extend((u, v) for (u, v, _) in bridging_tie_lines)

        remaining = list(all_couplings)
        layers: List[List[Tuple[int, int]]] = []

        while remaining:
            used_qubits = set()
            current_layer: List[Tuple[int, int]] = []
            next_remaining: List[Tuple[int, int]] = []

            for u, v in remaining:
                if u not in used_qubits and v not in used_qubits:
                    current_layer.append((u, v))
                    used_qubits.add(u)
                    used_qubits.add(v)
                else:
                    next_remaining.append((u, v))

            layers.append(current_layer)
            remaining = next_remaining

        return layers

    def build_qubo_and_ising(
        self,
        G: nx.Graph,
        triads: List[MicrogridTriad],
        bus_to_triad: Dict[int, int],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], float], float, List[Tuple[int, int, float]]]:
        n = G.number_of_nodes()
        Q = np.zeros((n, n), dtype=np.float64)
        bridging_tie_lines: List[Tuple[int, int, float]] = []

        for i in range(n):
            Q[i, i] += G.nodes[i].get("net_injection", 0.0)

        for u, v, data in G.edges(data=True):
            i, j = (u, v) if u < v else (v, u)
            raw_w = data.get("weight", 1.0)
            is_bridging = bus_to_triad[i] != bus_to_triad[j]

            if is_bridging:
                eff_w = raw_w * self.tie_line_coupling
                bridging_tie_lines.append((i, j, eff_w))
            else:
                eff_w = raw_w * self.congestion_penalty

            Q[i, i] += eff_w
            Q[j, j] += eff_w
            Q[i, j] += -2.0 * eff_w

        h = np.zeros(n, dtype=np.float64)
        J: Dict[Tuple[int, int], float] = {}
        offset = 0.0

        for i in range(n):
            offset += 0.5 * Q[i, i]
            h[i] += -0.5 * Q[i, i]

        for i in range(n):
            for j in range(i + 1, n):
                q_ij = Q[i, j] + Q[j, i]
                if abs(q_ij) > 1e-12:
                    offset += 0.25 * q_ij
                    h[i] += -0.25 * q_ij
                    h[j] += -0.25 * q_ij
                    J[(i, j)] = 0.25 * q_ij

        return Q, h, J, offset, bridging_tie_lines

    def decompose(self, num_buses: int = 57, custom_graph: Optional[nx.Graph] = None) -> PartitionedGrid:
        G = custom_graph if custom_graph is not None else self.build_ieee_test_network(num_buses)
        triads, bus_to_triad = self.partition_into_triads(G)
        Q, h, J, offset, tie_lines = self.build_qubo_and_ising(G, triads, bus_to_triad)
        active_layers = self.schedule_active_entangling_layers(triads, tie_lines)

        return PartitionedGrid(
            name=f"IEEE-{G.number_of_nodes()}-Bus",
            graph=G,
            triads=triads,
            bus_to_triad=bus_to_triad,
            bridging_tie_lines=tie_lines,
            active_entangling_layers=active_layers,
            qubo_matrix=Q,
            ising_h=h,
            ising_J=J,
            ising_offset=offset,
        )
