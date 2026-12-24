"""
Automated Unit & Invariant Test Suite for Phase 2a (IEEE 57-Bus & 118-Bus SS-QAOA)
Run via: python -m unittest discover -s tests -v
"""

import math
import unittest
import numpy as np
from qiskit import transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap, PassManager

from ss_qaoa_phase2.ieee_partitioner import HeavyHexTriadPartitioner
from ss_qaoa_phase2.adaptive_echo_router import (
    AdaptiveChiralEchoPass,
    AdaptiveEchoRouter,
    SEAM_INVARIANT_O,
    TRIPLE_ATTRACTOR_T,
    compute_fortet_lp_warm_start,
    compute_triad_simplex_telemetry,
)
from ss_qaoa_phase2.closed_loop_optimizer import evaluate_bitstring_energies
from benchmarks.benchmark_ieee_milp import solve_fortet_milp_highs, solve_greedy_local_search

class TestPhase2aSuite(unittest.TestCase):

    def setUp(self) -> None:
        self.partitioner = HeavyHexTriadPartitioner(seed=23779)
        self.grid_57 = self.partitioner.decompose(num_buses=57)
        self.grid_118 = self.partitioner.decompose(num_buses=118)

    def test_01_triad_partition_completeness(self) -> None:
        """Every bus in IEEE 57 & 118 must belong to exactly one triad of size <= 3."""
        for num_buses, grid in ((57, self.grid_57), (118, self.grid_118)):
            assigned = [b for t in grid.triads for b in t.buses]
            self.assertEqual(len(assigned), num_buses)
            self.assertEqual(set(assigned), set(range(num_buses)))
            for triad in grid.triads:
                self.assertLessEqual(len(triad.buses), 3)
                self.assertGreaterEqual(len(triad.buses), 1)

    def test_02_qubo_ising_exact_equivalence(self) -> None:
        """Verify E_QUBO(x) == E_Ising(z) + offset under x_i = (1 - z_i) / 2."""
        rng = np.random.default_rng(42)
        Q = self.grid_57.qubo_matrix
        h = self.grid_57.ising_h
        J = self.grid_57.ising_J
        offset = self.grid_57.ising_offset

        for _ in range(25):
            x = rng.integers(0, 2, size=57)
            z = 1 - 2 * x
            e_qubo = float(x @ Q @ x)
            e_ising = float(np.dot(h, z)) + sum(w * z[i] * z[j] for (i, j), w in J.items()) + offset
            self.assertAlmostEqual(e_qubo, e_ising, places=9)

    def test_03_conserved_simplex_invariant(self) -> None:
        """Verify E + B + C + O = 1.0000 and O = 0.0001 across all triads."""
        rng = np.random.default_rng(99)
        counts = {}
        for _ in range(200):
            bs = "".join(str(b) for b in rng.integers(0, 2, size=57))
            counts[bs] = counts.get(bs, 0) + 1

        tel = compute_triad_simplex_telemetry(counts=counts, grid=self.grid_57)
        self.assertGreaterEqual(tel.meta_lambda, 0.0)
        for state in tel.triad_states:
            self.assertAlmostEqual(state.O, SEAM_INVARIANT_O, places=6)
            total = state.E + state.B + state.C + state.O
            self.assertAlmostEqual(total, 1.0000, places=6)

    def test_04_zero_added_2q_gates_on_heavy_hex(self) -> None:
        """Verify AdaptiveChiralEchoPass adds strictly 0 two-qubit gates on 57Q & 118Q."""
        cmap = CouplingMap.from_heavy_hex(9)
        backend = GenericBackendV2(
            num_qubits=cmap.size(),
            coupling_map=cmap,
            basis_gates=["cz", "id", "rz", "sx", "x"],
            seed=23779,
        )
        router = AdaptiveEchoRouter(theta=TRIPLE_ATTRACTOR_T)

        for grid in (self.grid_57, self.grid_118):
            raw_qc = router.build_qaoa_ansatz(grid, [0.25, 0.5], [0.4, 0.2])
            routed_base = transpile(raw_qc, backend=backend, optimization_level=1, seed_transpiler=23779)

            echo_pass = AdaptiveChiralEchoPass(
                triads=grid.triads,
                triad_echo_intervals=router.compute_echo_allocation(grid),
                theta=TRIPLE_ATTRACTOR_T,
            )
            routed_ss = PassManager([echo_pass]).run(routed_base)

            cz_raw = routed_base.count_ops().get("cz", 0)
            cz_ss = routed_ss.count_ops().get("cz", 0)
            self.assertEqual(cz_raw, cz_ss)
            self.assertGreater(echo_pass.injected_echo_count, 0)

    def test_05_fortet_milp_and_warm_start_parity(self) -> None:
        """Verify Fortet HiGHS MILP lower-bounds Greedy LS and warm-start probabilities stay bounded."""
        milp_res = solve_fortet_milp_highs(self.grid_57, time_limit_s=10.0)
        greedy_e, _, _ = solve_greedy_local_search(self.grid_57.qubo_matrix)

        self.assertLessEqual(milp_res.objective_value, greedy_e + 1e-6)
        c_star = compute_fortet_lp_warm_start(self.grid_57, epsilon=0.05)
        self.assertEqual(c_star.shape, (57,))
        self.assertTrue(np.all((c_star >= 0.05) & (c_star <= 0.95)))

if __name__ == "__main__":
    unittest.main()
