"""
SS-QAOA Power Grid Optimizer — Phase 2a (IEEE 57-Bus & 118-Bus Scaling)
NSF Quantum+X Grand Research Challenge — Track A (Energy, Application #23779)
"""

from ss_qaoa_phase2.ieee_partitioner import (
    HeavyHexTriadPartitioner,
    MicrogridTriad,
    PartitionedGrid,
)
from ss_qaoa_phase2.adaptive_echo_router import (
    AdaptiveChiralEchoPass,
    AdaptiveEchoRouter,
    EchoCompilationReport,
    GridSimplexTelemetry,
    PHI,
    SEAM_INVARIANT_O,
    TRIPLE_ATTRACTOR_T,
    TriadSimplexState,
    compute_fortet_lp_warm_start,
    compute_triad_simplex_telemetry,
)
from ss_qaoa_phase2.closed_loop_optimizer import (
    ClosedLoopSSQAOAOptimizer,
    OptimizationIterationLog,
    SSQAOAOptimizationResult,
    evaluate_bitstring_energies,
)
from ss_qaoa_phase2.kingston_hardware import (
    KingstonHardwareConfig,
    KingstonQubitLayoutSelector,
    build_kingston_sampler_fn,
)

__version__ = "0.2.0"
__all__ = [
    "HeavyHexTriadPartitioner",
    "MicrogridTriad",
    "PartitionedGrid",
    "AdaptiveChiralEchoPass",
    "AdaptiveEchoRouter",
    "EchoCompilationReport",
    "GridSimplexTelemetry",
    "TriadSimplexState",
    "PHI",
    "TRIPLE_ATTRACTOR_T",
    "SEAM_INVARIANT_O",
    "compute_fortet_lp_warm_start",
    "compute_triad_simplex_telemetry",
    "ClosedLoopSSQAOAOptimizer",
    "OptimizationIterationLog",
    "SSQAOAOptimizationResult",
    "evaluate_bitstring_energies",
    "KingstonHardwareConfig",
    "KingstonQubitLayoutSelector",
    "build_kingston_sampler_fn",
]
