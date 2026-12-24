# SS-QAOA Power Grid Optimizer — Phase 2a (`ss-qaoa-energy-grid-phase2`)

**NSF Quantum+X Grand Research Challenge — Track A (Energy, Application #23779)**  
**Phase 1 Verified Hardware Baseline:** [`333universe/ss-qaoa-energy-grid`](https://github.com) (`v0.1.1`)

## Overview
Phase 2a scales **Simplex-Stabilized QAOA (SS-QAOA)** from 9–21 qubit microgrids to **IEEE 57-bus (57Q)** and **IEEE 118-bus (118Q)** transmission networks targeting IBM Heron r2 (`ibm_kingston`, 156Q) heavy-hex hardware:

1. **Heavy-Hex Triad Decomposition (`ss_qaoa_phase2/ieee_partitioner.py`):** Partitions IEEE 57-bus (19 triads, 80 branches) and 118-bus (40 triads, 186 branches) networks into coupled 3-bus microgrid triads with disjoint active entangling layer scheduling.
2. **Adaptive Meta-$\lambda$ Chiral Echo Compiler (`ss_qaoa_phase2/adaptive_echo_router.py`):** Projects sparse shots onto the conserved $3+1$ barycentric simplex ($E + B + C + O = 1.0000$, Seam invariant $O = 0.0001$) and injects zero-2Q-gate chiral echoes $X \rightarrow R_z(T) \rightarrow X \rightarrow R_z(-T)$ ($T = \pi\phi/3 \approx 1.6933\text{ rad}$) selectively onto congested bridging tie-lines, with optional Fortet LP + coordinate-polished warm-start initialization.
3. **Closed-Loop SPSA / COBYLA Optimizer (`ss_qaoa_phase2/closed_loop_optimizer.py`):** Updates variational angles $(\gamma, \beta)$ via CVaR + $\text{Meta-}\lambda$ regularized objectives with shock-damped step sizes.
4. **IBM Kingston Low-TLS Runner (`ss_qaoa_phase2/kingston_hardware.py`):** Pins congested bridging tie-lines onto the lowest-error heavy-hex couplers and interfaces directly with `qiskit_ibm_runtime.SamplerV2`.
5. **End-to-End Classical MILP Benchmarking (`benchmarks/benchmark_ieee_milp.py`):** Compares wall-clock runtime and optimality gap against exact Fortet-linearized HiGHS MILP and multi-start Greedy Local Search.

## Quickstart
```bash
pip install -e ".[sim,hardware]"
python -m unittest discover -s tests -v
python benchmarks/benchmark_ieee_milp.py

