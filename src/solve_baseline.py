#!/usr/bin/env python3
"""Uniform Hatano-Nelson baseline solver (L0) for non-hermitian-skin-sensor-v2."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import sys
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

REQUIRED_NS = [12, 20, 32, 48]
DELTA = 1e-6
OMEGA_SHIFTS = [-0.05, 0.0, 0.05]
EPS_DISORDER = [0.0, 0.02, -0.02]
J_MIN = 0.1
R_NONRECIP_MIN = 2.0
T_MIN_BY_N: Dict[int, float] = {
    12: 0.40,
    20: 0.15,
    32: 0.03,
    48: 0.005,
}


def build_uniform_h_scenario(
    n: int, omega: float, gamma: float, j_r: float, j_l: float, w_shift: float, eps: float
) -> np.ndarray:
    h = np.zeros((n, n), dtype=np.complex128)
    np.fill_diagonal(h, (omega - w_shift) - 1j * gamma)
    jr_e = j_r * (1.0 + eps)
    jl_e = j_l * (1.0 - eps)
    for k in range(n - 1):
        h[k + 1, k] = jr_e
        h[k, k + 1] = jl_e
    return h


def evaluate_uniform_robust(n: int, x: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Return (S_robust, worst_max_im, worst_g0_norm2, avg_gain, worst_trans_rl) across all 9 scenarios."""
    omega, gamma, j_r, j_l = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    avg_gain = max(0.0, -gamma)

    worst_max_im = -float("inf")
    worst_g0_norm2 = 0.0
    worst_trans_rl = float("inf")
    worst_s = float("inf")

    for w_shift in OMEGA_SHIFTS:
        for eps in EPS_DISORDER:
            h = build_uniform_h_scenario(n, omega, gamma, j_r, j_l, w_shift, eps)
            eigs = np.linalg.eigvals(h)
            worst_max_im = max(worst_max_im, float(np.max(np.imag(eigs))))

            try:
                g0 = np.linalg.inv(-h)
                g0_norm2 = float(np.linalg.norm(g0, ord=2))
                worst_g0_norm2 = max(worst_g0_norm2, g0_norm2)
                worst_trans_rl = min(worst_trans_rl, float(abs(g0[n - 1, 0])))
                h_delta = h.copy()
                h_delta[0, n - 1] += DELTA
                h_delta[n - 1, 0] += DELTA
                g_delta = np.linalg.inv(-h_delta)
                s_val = float(np.linalg.norm(g_delta - g0, ord="fro") / DELTA)
                worst_s = min(worst_s, s_val)
            except np.linalg.LinAlgError:
                return 0.0, worst_max_im, float("inf"), avg_gain, 0.0

    return worst_s, worst_max_im, worst_g0_norm2, avg_gain, worst_trans_rl


def solve_for_n(n: int, seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed + n)
    # Uniform connected nonreciprocal Hatano-Nelson baseline
    bounds = [
        (-5.0, 5.0),
        (0.1, 4.0),
        (J_MIN * R_NONRECIP_MIN, 2.0),
        (J_MIN, 2.0 / R_NONRECIP_MIN),
    ]

    t_min = T_MIN_BY_N[n]

    def objective(x: np.ndarray) -> float:
        s_val, max_im, g0_norm2, avg_gain, trans_rl = evaluate_uniform_robust(n, x)
        if not np.isfinite(s_val) or not np.isfinite(g0_norm2):
            return 1e6
        penalty = 0.0
        if max_im > -0.1:
            penalty += 1e4 * (max_im + 0.1) ** 2 + 100.0
        if g0_norm2 > 5.0:
            penalty += 1e4 * (g0_norm2 - 5.0) ** 2 + 100.0
        if trans_rl < t_min:
            penalty += 1e5 * (t_min - trans_rl) ** 2 + 100.0
        if avg_gain > 0.25:
            penalty += 1e4 * (avg_gain - 0.25) ** 2 + 100.0
        if x[2] < R_NONRECIP_MIN * x[3]:
            penalty += 1e4 * (R_NONRECIP_MIN * x[3] - x[2]) ** 2 + 100.0
        return -s_val + penalty

    best_s = -1.0
    best_x = None

    init_guesses = [
        np.array([0.0, 0.85, 2.0, 1.0]),
        np.array([0.0, 1.05, 2.0, 1.0]),
        np.array([0.0, 1.25, 2.0, 1.0]),
        np.array([0.0, 1.45, 2.0, 0.8]),
        np.array([0.0, 0.70, 1.0, 0.5]),
        np.array([0.0, 0.90, 1.4, 0.7]),
    ]
    for _ in range(10):
        j_l0 = rng.uniform(0.4, 1.0)
        j_r0 = rng.uniform(R_NONRECIP_MIN * j_l0, 2.0)
        init_guesses.append(
            np.array(
                [
                    rng.uniform(-0.3, 0.3),
                    rng.uniform(0.6, 1.6),
                    j_r0,
                    j_l0,
                ]
            )
        )

    cons = [
        {"type": "ineq", "fun": lambda x: -0.1 - 1e-5 - evaluate_uniform_robust(n, x)[1]},
        {"type": "ineq", "fun": lambda x: 5.0 - 1e-5 - evaluate_uniform_robust(n, x)[2]},
        {"type": "ineq", "fun": lambda x: evaluate_uniform_robust(n, x)[4] - t_min - 1e-6},
        {"type": "ineq", "fun": lambda x: x[2] - R_NONRECIP_MIN * x[3] - 1e-6},
    ]

    for x0 in init_guesses:
        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 120, "ftol": 1e-8},
        )
        x_cand = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
        s_val, max_im, g0_norm2, avg_gain, trans_rl = evaluate_uniform_robust(n, x_cand)
        if (
            max_im <= -0.1 - 1e-7
            and g0_norm2 <= 5.0 - 1e-7
            and trans_rl >= t_min + 1e-7
            and avg_gain <= 0.25 - 1e-7
            and x_cand[2] >= R_NONRECIP_MIN * x_cand[3] - 1e-7
        ):
            if s_val > best_s:
                best_s = s_val
                best_x = x_cand.copy()

    if best_x is None:
        best_x = np.array([0.0, 1.25, 2.0, 1.0])
        best_s, _, _, _, _ = evaluate_uniform_robust(n, best_x)

    omega, gamma, j_r, j_l = [float(v) for v in best_x]
    return {
        "N": n,
        "omega": [omega] * n,
        "gamma": [gamma] * n,
        "J_R": [j_r] * (n - 1),
        "J_L": [j_l] * (n - 1),
        "_approx_S": best_s,
    }


def main() -> int:
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submissions")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "baseline.json")

    cases = {}
    for n in REQUIRED_NS:
        res = solve_for_n(n)
        approx_s = res.pop("_approx_S")
        cases[str(n)] = res
        print(
            f"Baseline N={n}: approx S_robust={approx_s:.6f}, omega={res['omega'][0]:.4f}, "
            f"gamma={res['gamma'][0]:.4f}, J_R={res['J_R'][0]:.4f}, J_L={res['J_L'][0]:.4f}"
        )

    payload = {
        "benchmark": "non-hermitian-skin-sensor-v2",
        "solver": "uniform_hatano_nelson_baseline",
        "cases": cases,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
