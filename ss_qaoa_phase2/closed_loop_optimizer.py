"""
Closed-Loop Meta-λ-Guided SPSA & COBYLA Optimizer for SS-QAOA
Repository: 333universe/ss-qaoa-energy-grid-phase2
NSF Quantum+X Grand Research Challenge — Track A (Energy, #23779)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.providers import BackendV2
from scipy.optimize import minimize

from ss_qaoa_phase2.adaptive_echo_router import (
    AdaptiveEchoRouter,
    EchoCompilationReport,
    GridSimplexTelemetry,
    SEAM_INVARIANT_O,
    compute_triad_simplex_telemetry,
)
from ss_qaoa_phase2.ieee_partitioner import PartitionedGrid


@dataclass
class OptimizationIterationLog:
    iteration: int
    mean_energy: float
    cvar_energy: float
    best_energy: float
    meta_lambda: float
    mean_E: float
    mean_B: float
    mean_C: float
    seam_O: float
    shocked_triads: int
    injected_echoes: int
    compile_time_ms: float
    execution_time_ms: float


@dataclass
class SSQAOAOptimizationResult:
    grid_name: str
    optimizer_method: str
    best_bitstring: str
    best_energy: float
    final_mean_energy: float
    final_meta_lambda: float
    optimal_gammas: np.ndarray
    optimal_betas: np.ndarray
    total_wall_time_s: float
    total_compile_time_s: float
    total_execution_time_s: float
    total_shots: int
    history: List[OptimizationIterationLog] = field(default_factory=list)


def evaluate_bitstring_energies(
    counts: Dict[str, int],
    qubo_matrix: np.ndarray,
    cvar_alpha: float = 0.25,
) -> Tuple[float, float, float, str]:
    n = qubo_matrix.shape[0]
    total_shots = sum(counts.values())
    if total_shots == 0:
        raise ValueError("Empty measurement counts dictionary.")

    unique_bitstrings = list(counts.keys())
    weights = np.array([counts[b] for b in unique_bitstrings], dtype=np.float64)
    probs = weights / total_shots

    X = np.zeros((len(unique_bitstrings), n), dtype=np.float64)
    ordered_strings: List[str] = []
    for row_idx, raw_b in enumerate(unique_bitstrings):
        clean = raw_b.replace(" ", "").zfill(n)
        q_order = clean[::-1]
        ordered_strings.append(q_order)
        X[row_idx] = np.fromiter((int(ch) for ch in q_order), dtype=np.float64, count=n)

    energies = np.einsum("bi,ij,bj->b", X, qubo_matrix, X)

    mean_energy = float(np.dot(probs, energies))
    best_idx = int(np.argmin(energies))
    best_energy = float(energies[best_idx])
    best_bitstring = ordered_strings[best_idx]

    order = np.argsort(energies)
    sorted_e = energies[order]
    sorted_p = probs[order]
    cum_p = np.cumsum(sorted_p)

    cutoff_idx = int(np.searchsorted(cum_p, cvar_alpha, side="right"))
    if cutoff_idx == 0:
        cvar_energy = float(sorted_e[0])
    else:
        tail_e = sorted_e[: cutoff_idx + 1]
        tail_p = sorted_p[: cutoff_idx + 1].copy()
        excess = np.sum(tail_p) - cvar_alpha
        if excess > 0:
            tail_p[-1] = max(0.0, tail_p[-1] - excess)
        cvar_energy = float(np.dot(tail_p, tail_e) / max(1e-12, np.sum(tail_p)))

    return mean_energy, cvar_energy, best_energy, best_bitstring


class ClosedLoopSSQAOAOptimizer:
    def __init__(
        self,
        router: AdaptiveEchoRouter,
        sampler_fn: Callable[[QuantumCircuit, int], Dict[str, int]],
        shots: int = 2048,
        cvar_alpha: float = 0.25,
        meta_lambda_weight: float = 0.35,
        backend: Optional[BackendV2] = None,
        optimization_level: int = 1,
        seed: int = 23779,
    ) -> None:
        self.router = router
        self.sampler_fn = sampler_fn
        self.shots = shots
        self.cvar_alpha = cvar_alpha
        self.meta_lambda_weight = meta_lambda_weight
        self.backend = backend
        self.optimization_level = optimization_level
        self.rng = np.random.default_rng(seed)

        self._latest_telemetry: Optional[GridSimplexTelemetry] = None
        self._history: List[OptimizationIterationLog] = []
        self._best_bitstring: str = ""
        self._best_energy: float = float("inf")
        self._total_compile_s: float = 0.0
        self._total_exec_s: float = 0.0
        self._total_shots: int = 0
        self._eval_counter: int = 0

    def _evaluate_params(
        self,
        grid: PartitionedGrid,
        params: np.ndarray,
        record_log: bool = True,
    ) -> Tuple[float, float, GridSimplexTelemetry, EchoCompilationReport]:
        p = len(params) // 2
        gammas = params[:p]
        betas = params[p:]

        report = self.router.compile_adaptive_circuit(
            grid=grid,
            gammas=gammas,
            betas=betas,
            telemetry=self._latest_telemetry,
            backend=self.backend,
            optimization_level=self.optimization_level,
        )
        self._total_compile_s += report.compile_time_ms / 1000.0

        t_exec0 = time.perf_counter()
        counts = self.sampler_fn(report.compiled_circuit, self.shots)
        exec_ms = (time.perf_counter() - t_exec0) * 1000.0
        self._total_exec_s += exec_ms / 1000.0
        self._total_shots += sum(counts.values())

        mean_e, cvar_e, batch_best_e, batch_best_bits = evaluate_bitstring_energies(
            counts=counts,
            qubo_matrix=grid.qubo_matrix,
            cvar_alpha=self.cvar_alpha,
        )

        if batch_best_e < self._best_energy:
            self._best_energy = batch_best_e
            self._best_bitstring = batch_best_bits

        telemetry = compute_triad_simplex_telemetry(counts=counts, grid=grid)
        self._latest_telemetry = telemetry

        loss = cvar_e + self.meta_lambda_weight * telemetry.meta_lambda

        if record_log:
            self._eval_counter += 1
            self._history.append(
                OptimizationIterationLog(
                    iteration=self._eval_counter,
                    mean_energy=mean_e,
                    cvar_energy=cvar_e,
                    best_energy=self._best_energy,
                    meta_lambda=telemetry.meta_lambda,
                    mean_E=telemetry.mean_E,
                    mean_B=telemetry.mean_B,
                    mean_C=telemetry.mean_C,
                    seam_O=SEAM_INVARIANT_O,
                    shocked_triads=len(telemetry.shocked_triad_ids),
                    injected_echoes=report.injected_chiral_echoes,
                    compile_time_ms=report.compile_time_ms,
                    execution_time_ms=exec_ms,
                )
            )

        return loss, mean_e, telemetry, report

    def optimize_spsa(
        self,
        grid: PartitionedGrid,
        p_layers: int = 2,
        maxiter: int = 25,
        a0: float = 0.18,
        c0: float = 0.12,
        alpha: float = 0.602,
        gamma_exp: float = 0.101,
        init_params: Optional[np.ndarray] = None,
    ) -> SSQAOAOptimizationResult:
        t_wall0 = time.perf_counter()
        self._reset_state()

        if init_params is not None:
            theta = np.array(init_params, dtype=np.float64)
        else:
            gammas_init = np.linspace(0.25, 0.75, p_layers)
            betas_init = np.linspace(0.65, 0.20, p_layers)
            theta = np.concatenate([gammas_init, betas_init])

        A = 0.1 * maxiter
        n_triads = max(1, len(grid.triads))

        for k in range(1, maxiter + 1):
            shock_fraction = (
                len(self._latest_telemetry.shocked_triad_ids) / n_triads
                if self._latest_telemetry is not None
                else 0.0
            )
            stability_scale = 0.65 if shock_fraction > 0.25 else 1.0

            ak = stability_scale * a0 / ((k + A) ** alpha)
            ck = stability_scale * c0 / (k ** gamma_exp)

            delta = self.rng.choice([-1.0, 1.0], size=theta.shape)
            theta_plus = theta + ck * delta
            theta_minus = theta - ck * delta

            loss_plus, _, _, _ = self._evaluate_params(grid, theta_plus, record_log=True)
            loss_minus, _, _, _ = self._evaluate_params(grid, theta_minus, record_log=False)

            grad_est = (loss_plus - loss_minus) / (2.0 * ck * delta)
            theta = theta - ak * grad_est

        _, final_mean_e, final_tel, _ = self._evaluate_params(grid, theta, record_log=True)
        total_wall_s = time.perf_counter() - t_wall0

        p = len(theta) // 2
        return SSQAOAOptimizationResult(
            grid_name=grid.name,
            optimizer_method="Meta-Lambda-SPSA",
            best_bitstring=self._best_bitstring,
            best_energy=self._best_energy,
            final_mean_energy=final_mean_e,
            final_meta_lambda=final_tel.meta_lambda,
            optimal_gammas=theta[:p],
            optimal_betas=theta[p:],
            total_wall_time_s=total_wall_s,
            total_compile_time_s=self._total_compile_s,
            total_execution_time_s=self._total_exec_s,
            total_shots=self._total_shots,
            history=list(self._history),
        )

    def optimize_cobyla(
        self,
        grid: PartitionedGrid,
        p_layers: int = 2,
        maxiter: int = 40,
        rhobeg: float = 0.25,
        init_params: Optional[np.ndarray] = None,
    ) -> SSQAOAOptimizationResult:
        t_wall0 = time.perf_counter()
        self._reset_state()

        if init_params is not None:
            theta0 = np.array(init_params, dtype=np.float64)
        else:
            gammas_init = np.linspace(0.25, 0.75, p_layers)
            betas_init = np.linspace(0.65, 0.20, p_layers)
            theta0 = np.concatenate([gammas_init, betas_init])

        def objective(x: np.ndarray) -> float:
            loss, _, _, _ = self._evaluate_params(grid, x, record_log=True)
            return loss

        res = minimize(
            objective,
            theta0,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": rhobeg},
        )

        _, final_mean_e, final_tel, _ = self._evaluate_params(grid, res.x, record_log=True)
        total_wall_s = time.perf_counter() - t_wall0

        p = len(res.x) // 2
        return SSQAOAOptimizationResult(
            grid_name=grid.name,
            optimizer_method="Meta-Lambda-COBYLA",
            best_bitstring=self._best_bitstring,
            best_energy=self._best_energy,
            final_mean_energy=final_mean_e,
            final_meta_lambda=final_tel.meta_lambda,
            optimal_gammas=res.x[:p],
            optimal_betas=res.x[p:],
            total_wall_time_s=total_wall_s,
            total_compile_time_s=self._total_compile_s,
            total_execution_time_s=self._total_exec_s,
            total_shots=self._total_shots,
            history=list(self._history),
        )

    def _reset_state(self) -> None:
        self._latest_telemetry = None
        self._history = []
        self._best_bitstring = ""
        self._best_energy = float("inf")
        self._total_compile_s = 0.0
        self._total_exec_s = 0.0
        self._total_shots = 0
        self._eval_counter = 0

