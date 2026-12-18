# Specification: `non-hermitian-skin-sensor-v2`

## 1. Physical Model

We consider a 1D $N$-site non-Hermitian Hatano-Nelson tight-binding chain with open boundary conditions for $N \in \{12, 20, 32, 48\}$.

For a given frequency detuning $\omega_{\text{shift}} \in \{-0.05, 0.0, +0.05\}$ and coupling disorder $\varepsilon \in \{0.0, +0.02, -0.02\}$, the scenario Hamiltonian $H(\omega_{\text{shift}}, \varepsilon)$ is tridiagonal:
- Diagonal: $H_{k,k} = (\omega_k - \omega_{\text{shift}}) - i \gamma_k$ for $k = 0, \dots, N-1$
- Subdiagonal (rightward hopping): $H_{k+1,k} = J_R[k](1 + \varepsilon)$ for $k = 0, \dots, N-2$
- Superdiagonal (leftward hopping): $H_{k,k+1} = J_L[k](1 - \varepsilon)$ for $k = 0, \dots, N-2$

This defines **9 scenarios** per chain length $N$.

## 2. Broadband & Disorder-Robust Sensitivity Objective

A weak boundary-coupling perturbation $V = |0\rangle\langle N-1| + |N-1\rangle\langle 0|$ of strength $\delta = 10^{-6}$ is applied:
$$H(\omega_{\text{shift}}, \varepsilon, \delta) = H(\omega_{\text{shift}}, \varepsilon) + \delta V.$$

Define the unperturbed and perturbed Green's functions:
$$G_0(\omega_{\text{shift}}, \varepsilon) = (-H(\omega_{\text{shift}}, \varepsilon))^{-1}, \qquad G(\omega_{\text{shift}}, \varepsilon, \delta) = (-H(\omega_{\text{shift}}, \varepsilon, \delta))^{-1}.$$

The objective (to maximize) is the **worst-case** Frobenius-norm boundary sensitivity across all 9 scenarios:
$$S_{\text{robust}}(N) = \min_{(\omega_{\text{shift}}, \varepsilon)} \frac{\|G(\omega_{\text{shift}}, \varepsilon, \delta) - G_0(\omega_{\text{shift}}, \varepsilon)\|_F}{\delta}.$$

### Why 9-Scenario Robustness and End-to-End Transmission Defeat Trivial Saturation
In the single-frequency v1 formulation ($\omega_{\text{shift}} = 0, \varepsilon = 0$), a disconnected chain ($J_R = J_L = 0, \gamma_k = 0.2, \omega_k = 0$) trivially saturates the first-order norm ceiling $25\sqrt{2}$ (for the exact finite-difference quotient at $\delta = 10^{-6}$, the elementary upper bound from $\|G_0\|_2 \le 5.0$ and $\|V\|_2 = 1$ is $\frac{25\sqrt{2}}{1 - 5\delta}$). Requiring broadband sensitivity across $\omega_{\text{shift}} \in \{-0.05, 0.0, +0.05\}$ and coupling-disorder robustness across $\varepsilon \in \{0.0, \pm 0.02\}$ penalizes both single-pole resonance roll-off and fragile fine-tuned exceptional points. In addition, enforcing an $N$-dependent rightward end-to-end Green's function transmission floor $|G_0[N-1, 0]| \ge T_{\min}(N)$ prevents placing high loss ($\gamma_1 = \gamma_{N-2} = 4.0$) to decouple 4-site end blocks from the bulk chain, ensuring that the signal traverses the bulk and chain length $N$ drives $S_{\text{robust}}(N)$.

## 3. Parameter Bounds & Constraints

For each $N \in \{12, 20, 32, 48\}$:
- **Bounds**:
  - $0.1 \le J_R[k], J_L[k] \le 2.0$ (prevents disconnected bulk bonds / decoupled dimers)
  - $|\omega_k| \le 5.0$
  - $-1.0 \le \gamma_k \le 4.0$
- **Nonreciprocity (every bond $k = 0, \dots, N-2$)**:
  $$J_R[k] \ge 2.0 \, J_L[k]$$
  (enforces strict Hatano-Nelson nonreciprocity and nonzero point-gap winding across the chain)
- **Gain budget**:
  $$\text{avg\_gain} = \frac{1}{N} \sum_{k=0}^{N-1} \max(0, -\gamma_k) \le 0.25$$
- **Dynamical stability (all 9 scenarios)**:
  $$\max_j \operatorname{Im}(\lambda_j(H(\omega_{\text{shift}}, \varepsilon))) \le -0.1$$
- **Resolvent norm cap (all 9 scenarios)**:
  $$\|G_0(\omega_{\text{shift}}, \varepsilon)\|_2 \le 5.0$$
- **End-to-end rightward transmission floor (all 9 scenarios)**:
  $$|G_0(\omega_{\text{shift}}, \varepsilon)_{N-1, 0}| \ge T_{\min}(N), \quad T_{\min}(12) = 0.40, \; T_{\min}(20) = 0.15, \; T_{\min}(32) = 0.03, \; T_{\min}(48) = 0.005$$
  (prevents decoupling boundary sites $\{0, 1\}$ and $\{N-2, N-1\}$ from the bulk chain)

## 4. Verification & Tier Ladder

`check.py` enforces all bounds and constraints across all 9 scenarios and evaluates $S_{\text{robust}}(N)$ and $|G_0[N-1, 0]|$ using `mpmath` at `dps = 50` decimal digits of precision.

Submissions are scored by $\min_{N \in \{12,20,32,48\}} S_{\text{robust}}(N)$:
- **L0**: $\min S_{\text{robust}} \ge 1.8$
- **L1**: $\min S_{\text{robust}} \ge 15.0$
- **L2**: $\min S_{\text{robust}} \ge 16.8$
- **L3**: $\min S_{\text{robust}} \ge 26.5$

## 5. Open Question

Does a `check.py`-feasible design achieve $\min_{N \in \{12,20,32,48\}} S_{\text{robust}}(N) > 26.74111$ (for the exact $\delta = 10^{-6}$ finite-difference quotient evaluated by `check.py`)?
