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

### Why 9-Scenario Robustness Defeats Single-Pole Saturation
In the single-frequency v1 formulation ($\omega_{\text{shift}} = 0, \varepsilon = 0$), a disconnected chain ($J_R = J_L = 0, \gamma_k = 0.2, \omega_k = 0$) trivially saturates the submultiplicativity upper bound $\|G_0 V G_0\|_F \le \|G_0\|_2^2 \|V\|_F = 25\sqrt{2} \approx 35.3553$. Requiring broadband sensitivity across $\omega_{\text{shift}} \in \{-0.05, 0.0, +0.05\}$ and coupling-disorder robustness across $\varepsilon \in \{0.0, \pm 0.02\}$ penalizes both single-pole resonance roll-off (where $|G_0(\pm 0.05)|$ drops below $5.0$) and fragile fine-tuned exceptional points, preventing trivial saturation of $25\sqrt{2}$.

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

## 4. Verification & Tier Ladder

`check.py` enforces all bounds and constraints across all 9 scenarios and evaluates $S_{\text{robust}}(N)$ using `mpmath` at `dps = 50` decimal digits of precision.

Submissions are scored by $\min_{N \in \{12,20,32,48\}} S_{\text{robust}}(N)$:
- **L0**: $\min S_{\text{robust}} \ge 13.5$
- **L1**: $\min S_{\text{robust}} \ge 29.0$
- **L2**: $\min S_{\text{robust}} \ge 31.3$
- **L3**: $\min S_{\text{robust}} \ge 33.2$

## 5. Open Question

Can a feasible constrained design verified by `check.py` (satisfying $0.1 \le J_L[k], J_R[k] \le 2.0$, $J_R[k] \ge 2.0 \, J_L[k]$, and all stability, gain-budget, and resolvent-norm constraints across all 9 scenarios) achieve $\min_{N \in \{12,20,32,48\}} S_{\text{robust}}(N) > 33.28297$, or can an explicit upper bound strictly below $25\sqrt{2} \approx 35.3553$ be proved on the constrained supremum?
