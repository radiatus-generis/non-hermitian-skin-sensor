# non-hermitian-skin-sensor-v2

An OpenRSI physics-commons benchmark for optimizing a 1D non-Hermitian Hatano-Nelson skin-effect boundary sensor under broadband detuning and coupling disorder.

## Overview

Given an $N$-site non-Hermitian chain $H_0$ ($N \in \{12, 20, 32, 48\}$), maximize the worst-case boundary-perturbation sensitivity across **9 scenarios** ($\omega_{\text{shift}} \in \{-0.05, 0.0, +0.05\}$ and coupling disorder $\varepsilon \in \{0.0, +0.02, -0.02\}$):
$$S_{\text{robust}}(N) = \min_{(\omega_{\text{shift}}, \varepsilon)} \frac{\|(-H(\omega_{\text{shift}}, \varepsilon) - \delta V)^{-1} - (-H(\omega_{\text{shift}}, \varepsilon))^{-1}\|_F}{\delta}, \quad V = |0\rangle\langle N-1| + |N-1\rangle\langle 0|, \quad \delta = 10^{-6},$$
subject to bulk connectivity ($0.1 \le J_L[k], J_R[k] \le 2.0$), strict nonreciprocity ($J_R[k] \ge 2.0\, J_L[k]$), stability ($\max \operatorname{Im}(\operatorname{eig}(H)) \le -0.1$), resolvent norm ($\|G_0\|_2 \le 5.0$), end-to-end rightward transmission ($|G_0[N-1, 0]| \ge T_{\min}(N)$ with $T_{\min}(12,20,32,48) = (0.40, 0.15, 0.03, 0.005)$), and gain-budget ($\text{avg\_gain} \le 0.25$) constraints across all 9 scenarios.

Requiring bulk connectivity, strict nonreciprocity, end-to-end bulk transmission, and broadband + disorder robustness prevents disconnected-dimer and decoupled-end-block collapse, prevents single-pole saturation of the $\frac{25\sqrt{2}}{1 - 5\delta}$ finite-difference bound, and makes chain length $N$ and Hatano-Nelson skin amplification essential. See [SPEC.md](SPEC.md) and [problem.yaml](problem.yaml) for full details.

## Open Question

Does a `check.py`-feasible design achieve $\min_{N \in \{12,20,32,48\}} S_{\text{robust}}(N) > 26.74111$ (for the exact $\delta = 10^{-6}$ finite-difference quotient evaluated by `check.py`)?

## Repository Structure

- `check.py` — Standalone deterministic verifier using `mpmath` (`dps=50`) across all 9 scenarios.
- `src/solve_baseline.py` — Uniform connected Hatano-Nelson baseline (`L0`) tuned via `scipy.optimize`.
- `src/solve_challenger.py` — Multi-start site-dependent optimizer (`L-BFGS-B` with exact Woodbury rank-2 analytical gradients, $C^1$-smooth all-singular-value penalty, gain-assisted starts, and soft-min continuation) generating `L1`, `L2`, and `L3` submissions.
- `submissions/` — Verified JSON submissions (`baseline.json`, `challenger_l1.json`, `challenger_l2.json`, `challenger_l3.json`).
- `SHA256SUMS` — SHA-256 checksums for all deliverable files.

## Quickstart

```bash
# Verify all submissions
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 check.py submissions/*.json

# Re-run solvers
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/solve_baseline.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 src/solve_challenger.py
```

## Contributors

- Demetrio Belenky | Independent researcher | radiatus-generis | proposer, checker-author, solver

## License

Apache-2.0 (see [LICENSE](LICENSE)).
