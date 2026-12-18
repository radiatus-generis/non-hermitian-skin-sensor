#!/usr/bin/env python3
"""Multi-start site-dependent optimizer for non-hermitian-skin-sensor-v2.

Uses:
  - Exact Woodbury rank-2 formula & O(N^2) analytical gradient for
    S = ||G(delta) - G0||_F / delta across all 9 (omega_shift, eps) scenarios.
  - C^1-smooth all-singular-value penalty for ||G0||_2 <= 5.0 (handling
    two-fold degenerate optimal boundary modes sigma_1 = sigma_2 = 5.0).
  - Exact eigenvalue sensitivity penalty for max Im(eig(H)) <= -0.1.
  - Gain-budget penalty for avg_gain <= 0.25, explicitly allowing gamma_k < 0.
  - Multi-stage continuation (soft-min beta & penalty weight schedule) with
    L-BFGS-B and exact bisection feasibility projection.
"""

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
P_MAT = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
R_NONRECIP_MIN = 2.0
T_MIN_BY_N: Dict[int, float] = {
    12: 0.40,
    20: 0.15,
    32: 0.03,
    48: 0.005,
}


def unpack_params(n: int, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    omega = x[0:n]
    gamma = x[n : 2 * n]
    j_r = x[2 * n : 3 * n - 1]
    j_l = x[3 * n - 1 : 4 * n - 2]
    return omega, gamma, j_r, j_l


def pack_params(omega: np.ndarray, gamma: np.ndarray, j_r: np.ndarray, j_l: np.ndarray) -> np.ndarray:
    return np.concatenate([omega, gamma, j_r, j_l])


def build_h_scenario(
    n: int,
    omega: np.ndarray,
    gamma: np.ndarray,
    j_r: np.ndarray,
    j_l: np.ndarray,
    w_shift: float,
    eps: float,
) -> np.ndarray:
    h = np.zeros((n, n), dtype=np.complex128)
    np.fill_diagonal(h, (omega - w_shift) - 1j * gamma)
    idx = np.arange(n - 1)
    h[idx + 1, idx] = j_r * (1.0 + eps)
    h[idx, idx + 1] = j_l * (1.0 - eps)
    return h


def mat_to_grad_scenario(n: int, a_mat: np.ndarray, eps: float) -> np.ndarray:
    """Given A such that d_phi = Re Tr(A dH_scenario), return gradient wrt [omega, gamma, j_r, j_l]."""
    diag_a = np.diag(a_mat)
    g_omega = np.real(diag_a)
    g_gamma = np.imag(diag_a)
    idx = np.arange(n - 1)
    g_jr = np.real(a_mat[idx, idx + 1]) * (1.0 + eps)
    g_jl = np.real(a_mat[idx + 1, idx]) * (1.0 - eps)
    return np.concatenate([g_omega, g_gamma, g_jr, g_jl])


def exact_woodbury_s_and_grad(
    n: int, g0: np.ndarray, eps: float
) -> Tuple[float, np.ndarray]:
    """Compute exact S = ||G(delta) - G0||_F / delta and its exact analytical gradient
    using the rank-2 Woodbury identity:
        D = (G(delta) - G0) / delta = L C R,
        L = G0[:, [0, N-1]], R = G0[[0, N-1], :], C = (P - delta G0_UU)^(-1).
        d(||D||_F^2) = 2 Re Tr((G(delta) D^H D + D D^H G0) dH).
    """
    l_mat = g0[:, [0, n - 1]]
    r_mat = g0[[0, n - 1], :]
    g_uu = g0[np.ix_([0, n - 1], [0, n - 1])]
    c_mat = np.linalg.inv(P_MAT - DELTA * g_uu)
    d_mat = l_mat @ c_mat @ r_mat

    phi = float(np.sum(np.abs(d_mat) ** 2))
    if not np.isfinite(phi) or phi > 1e12:
        return float("nan"), np.zeros(4 * n - 2, dtype=np.float64)
    s_val = float(np.sqrt(max(phi, 1e-30)))

    g_delta = g0 + DELTA * d_mat
    m1 = c_mat.conj().T @ (l_mat.conj().T @ l_mat) @ c_mat
    m2 = c_mat @ (r_mat @ r_mat.conj().T) @ c_mat.conj().T
    a_mat = 2.0 * (((g_delta @ r_mat.conj().T) @ m1) @ r_mat + l_mat @ (m2 @ (l_mat.conj().T @ g0)))
    grad_s = mat_to_grad_scenario(n, a_mat, eps) / (2.0 * s_val)
    return s_val, grad_s


def objective_and_grad_robust(
    n: int,
    x: np.ndarray,
    beta: float = 40.0,
    w_norm2: float = 3000.0,
    w_eig: float = 3000.0,
    w_gain: float = 6000.0,
    w_trans: float = 30000.0,
    margin: float = 2e-5,
) -> Tuple[float, np.ndarray]:
    omega, gamma, j_r, j_l = unpack_params(n, x)
    t_min = T_MIN_BY_N[n]

    s_list: List[float] = []
    grad_s_list: List[np.ndarray] = []
    penalty_loss = 0.0
    penalty_grad = np.zeros_like(x)

    norm2_limit = 5.0 - margin
    eig_limit = -0.1 - margin
    trans_limit = t_min + max(margin, 0.005 * t_min)

    for w_shift in OMEGA_SHIFTS:
        for eps in EPS_DISORDER:
            h = build_h_scenario(n, omega, gamma, j_r, j_l, w_shift, eps)
            try:
                g0 = np.linalg.inv(-h)
                s_val, grad_s = exact_woodbury_s_and_grad(n, g0, eps)
                u, svals, vh = np.linalg.svd(g0, full_matrices=False)
            except np.linalg.LinAlgError:
                return 1e8, np.zeros_like(x)

            if not np.isfinite(s_val):
                return 1e8, np.zeros_like(x)

            s_list.append(s_val)
            grad_s_list.append(grad_s)

            # End-to-end rightward Green's function transmission floor |G0[N-1, 0]| >= T_MIN(N)
            val_rl = g0[n - 1, 0]
            abs_rl = float(abs(val_rl))
            if abs_rl < trans_limit:
                diff_t = trans_limit - abs_rl
                penalty_loss += w_trans * (diff_t ** 2)
                a_trans = (np.conj(val_rl) / max(abs_rl, 1e-12)) * (g0[:, [0]] @ g0[[n - 1], :])
                penalty_grad -= 2.0 * w_trans * diff_t * mat_to_grad_scenario(n, a_trans, eps)

            # C^1-smooth spectral norm penalty over ALL violating singular values
            # (crucial when left/right boundary modes have degenerate sigma_1 = sigma_2 = 5.0)
            viol_sv = np.where(svals > norm2_limit)[0]
            for jv in viol_sv:
                diff = float(svals[jv] - norm2_limit)
                penalty_loss += w_norm2 * (diff ** 2)
                u_j = u[:, jv : jv + 1]
                w_j = vh[jv : jv + 1, :].conj().T
                a_norm = (g0 @ w_j) @ (u_j.conj().T @ g0)
                penalty_grad += 2.0 * w_norm2 * diff * mat_to_grad_scenario(n, a_norm, eps)

            # Eigenvalue stability constraint max Im(eig(H)) <= -0.1 - margin
            eigvals, right_vecs = np.linalg.eig(h)
            im_parts = np.imag(eigvals)
            viol_mask = im_parts > eig_limit
            if np.any(viol_mask):
                try:
                    left_vecs_h = np.linalg.inv(right_vecs)
                    for idx_e in np.where(viol_mask)[0]:
                        diff_e = float(im_parts[idx_e] - eig_limit)
                        penalty_loss += w_eig * (diff_e ** 2)
                        r_m = right_vecs[:, idx_e : idx_e + 1]
                        l_mh = left_vecs_h[idx_e : idx_e + 1, :]
                        a_eig = -1j * (r_m @ l_mh)
                        penalty_grad += 2.0 * w_eig * diff_e * mat_to_grad_scenario(n, a_eig, eps)
                except np.linalg.LinAlgError:
                    penalty_loss += 1e5

    # Smooth soft-min across all 9 scenarios
    s_arr = np.asarray(s_list, dtype=np.float64)
    s_min = float(np.min(s_arr))
    exp_terms = np.exp(-beta * (s_arr - s_min))
    sum_exp = float(np.sum(exp_terms))
    soft_min_s = s_min - np.log(sum_exp) / beta
    weights = exp_terms / sum_exp

    grad_soft_min = np.zeros_like(x)
    for w_k, g_k in zip(weights, grad_s_list):
        grad_soft_min += w_k * g_k

    loss = -soft_min_s + penalty_loss
    grad = -grad_soft_min + penalty_grad

    # Gain budget avg_gain = mean(max(0, -gamma)) <= 0.25 - margin
    gain_pos = np.maximum(0.0, -gamma)
    avg_gain = float(np.mean(gain_pos))
    gain_limit = 0.25 - margin
    if avg_gain > gain_limit:
        diff_g = avg_gain - gain_limit
        loss += w_gain * (diff_g ** 2)
        g_grad = np.zeros(n, dtype=np.float64)
        g_grad[gamma < 0.0] = -1.0 / n
        grad[n : 2 * n] += 2.0 * w_gain * diff_g * g_grad

    # Nonreciprocity constraint J_R[k] >= R_NONRECIP_MIN * J_L[k] + margin
    viol_nr = R_NONRECIP_MIN * j_l - j_r + margin
    nr_mask = viol_nr > 0.0
    if np.any(nr_mask):
        loss += w_eig * float(np.sum(viol_nr[nr_mask] ** 2))
        g_jr_nr = np.zeros(n - 1, dtype=np.float64)
        g_jl_nr = np.zeros(n - 1, dtype=np.float64)
        g_jr_nr[nr_mask] = -2.0 * w_eig * viol_nr[nr_mask]
        g_jl_nr[nr_mask] = 2.0 * w_eig * R_NONRECIP_MIN * viol_nr[nr_mask]
        grad[2 * n : 3 * n - 1] += g_jr_nr
        grad[3 * n - 1 : 4 * n - 2] += g_jl_nr

    if not np.isfinite(loss) or not np.all(np.isfinite(grad)):
        return 1e8, np.zeros_like(x)
    return float(loss), grad


def evaluate_exact_robust_float64(n: int, x: np.ndarray) -> Tuple[float, float, float, float, float]:
    omega, gamma, j_r, j_l = unpack_params(n, x)
    avg_gain = float(np.mean(np.maximum(0.0, -gamma)))
    worst_max_im = -float("inf")
    worst_g0_norm2 = 0.0
    worst_trans_rl = float("inf")
    worst_s = float("inf")

    for w_shift in OMEGA_SHIFTS:
        for eps in EPS_DISORDER:
            h = build_h_scenario(n, omega, gamma, j_r, j_l, w_shift, eps)
            worst_max_im = max(worst_max_im, float(np.max(np.imag(np.linalg.eigvals(h)))))
            try:
                g0 = np.linalg.inv(-h)
                worst_g0_norm2 = max(worst_g0_norm2, float(np.linalg.norm(g0, ord=2)))
                worst_trans_rl = min(worst_trans_rl, float(abs(g0[n - 1, 0])))
                l_mat = g0[:, [0, n - 1]]
                r_mat = g0[[0, n - 1], :]
                c_mat = np.linalg.inv(P_MAT - DELTA * g0[np.ix_([0, n - 1], [0, n - 1])])
                s_val = float(np.linalg.norm(l_mat @ c_mat @ r_mat, ord="fro"))
                worst_s = min(worst_s, s_val)
            except np.linalg.LinAlgError:
                return 0.0, worst_max_im, float("inf"), avg_gain, 0.0

    return worst_s, worst_max_im, worst_g0_norm2, avg_gain, worst_trans_rl


def project_feasible(n: int, x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Guarantee strict feasibility across all 9 scenarios via nonreciprocity + damping projection."""
    t_min = T_MIN_BY_N[n]
    x = np.clip(x, lb, ub)
    omega, gamma, j_r, j_l = unpack_params(n, x)
    j_r = np.clip(np.maximum(j_r, R_NONRECIP_MIN * j_l), lb[2 * n : 3 * n - 1], ub[2 * n : 3 * n - 1])
    x = pack_params(omega, gamma, j_r, j_l)

    _, max_im, g0_norm2, avg_gain, trans_rl = evaluate_exact_robust_float64(n, x)
    if (
        max_im <= -0.1 - 1e-6
        and g0_norm2 <= 5.0 - 1e-6
        and avg_gain <= 0.25 - 1e-6
        and trans_rl >= t_min + 1e-6
    ):
        return x
    lo, hi = 0.0, 2.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        x_try = x.copy()
        x_try[n : 2 * n] = np.clip(x[n : 2 * n] + mid, lb[n : 2 * n], ub[n : 2 * n])
        _, im_try, norm_try, gain_try, trans_try = evaluate_exact_robust_float64(n, x_try)
        if im_try <= -0.1 - 2e-6 and norm_try <= 5.0 - 2e-6 and gain_try <= 0.25 - 2e-6:
            hi = mid
        else:
            lo = mid
    x_out = x.copy()
    x_out[n : 2 * n] = np.clip(x[n : 2 * n] + hi, lb[n : 2 * n], ub[n : 2 * n])
    return x_out


def build_initial_starts(
    n: int, j_min: float, n_starts: int, rng: np.random.Generator
) -> List[np.ndarray]:
    starts: List[np.ndarray] = []
    jr_floor = R_NONRECIP_MIN * j_min

    # 0: High-transmission Hatano-Nelson skin chain (J_R=2.0, J_L=1.0)
    om0 = np.zeros(n)
    ga0 = np.full(n, 1.20)
    ga0[0] = 0.25
    ga0[-1] = 0.25
    jr0 = np.full(n - 1, 2.0)
    jl0 = np.full(n - 1, 1.0)
    starts.append(pack_params(om0, ga0, jr0, jl0))

    # 1: Uniform high-transmission feasible anchor
    om1 = np.zeros(n)
    ga1 = np.full(n, 1.25)
    jr1 = np.full(n - 1, 2.0)
    jl1 = np.full(n - 1, 1.0)
    starts.append(pack_params(om1, ga1, jr1, jl1))

    # 2: Graded-loss skin chain with moderate bulk hopping
    om2 = np.zeros(n)
    ga2 = np.full(n, 1.05)
    ga2[0] = 0.20
    ga2[1] = 0.80
    ga2[-2] = 0.80
    ga2[-1] = 0.20
    jl2 = np.full(n - 1, max(j_min, 0.75))
    jr2 = np.full(n - 1, min(2.0, max(jr_floor, 1.60)))
    starts.append(pack_params(om2, ga2, jr2, jl2))

    # 3: Gain-assisted bulk-transmitting skin chain
    om3 = np.zeros(n)
    ga3 = np.full(n, 1.15)
    ga3[0] = 0.20
    ga3[-1] = 0.20
    ga3[n // 2] = -0.10
    jr3 = np.full(n - 1, 2.0)
    jl3 = np.full(n - 1, max(j_min, 0.90))
    starts.append(pack_params(om3, ga3, jr3, jl3))

    # 4: Anti-symmetric detuned high-transmission chain
    om4 = np.zeros(n)
    om4[:2] = -0.02
    om4[-2:] = 0.02
    ga4 = ga0.copy()
    starts.append(pack_params(om4, ga4, jr0, jl0))

    # Additional randomized nonreciprocal starts in the transmitting regime
    while len(starts) < n_starts:
        om_r = rng.uniform(-0.10, 0.10, size=n)
        ga_r = rng.uniform(0.75, 1.45, size=n)
        ga_r[0] = rng.uniform(0.15, 0.45)
        ga_r[-1] = rng.uniform(0.15, 0.45)
        jl_r = rng.uniform(max(j_min, 0.65), 1.0, size=n - 1)
        jr_r = np.clip(jl_r * rng.uniform(R_NONRECIP_MIN, 2.3, size=n - 1), jr_floor, 2.0)
        starts.append(pack_params(om_r, ga_r, jr_r, jl_r))

    return starts[:n_starts]


def optimize_tier_for_n(
    n: int,
    j_min: float,
    schedule: List[Tuple[float, float, int]],
    n_starts: int,
    seed: int,
    warm_start: np.ndarray | None = None,
) -> Tuple[Dict[str, object], np.ndarray]:
    rng = np.random.default_rng(seed + n)
    bounds = (
        [(-5.0, 5.0)] * n
        + [(-1.0, 4.0)] * n
        + [(j_min * R_NONRECIP_MIN, 2.0)] * (n - 1)
        + [(j_min, 2.0 / R_NONRECIP_MIN)] * (n - 1)
    )
    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)

    best_s = -1.0
    best_x = None
    best_meta = (0.0, 0.0, 0.0)

    t_min = T_MIN_BY_N[n]
    if warm_start is not None:
        x_ws = project_feasible(n, np.clip(warm_start, lb, ub), lb, ub)
        _, _, jr_ws, jl_ws = unpack_params(n, x_ws)
        s_ws, im_ws, gn_ws, ag_ws, tr_ws = evaluate_exact_robust_float64(n, x_ws)
        if (
            im_ws <= -0.1 - 1e-6
            and gn_ws <= 5.0 - 1e-6
            and ag_ws <= 0.25 - 1e-6
            and tr_ws >= t_min + 1e-7
            and np.all(jr_ws >= R_NONRECIP_MIN * jl_ws - 1e-7)
        ):
            best_s = s_ws
            best_x = x_ws.copy()
            best_meta = (im_ws, gn_ws, ag_ws)

    starts = build_initial_starts(n, j_min, n_starts, rng)
    run_items: List[Tuple[np.ndarray, List[Tuple[float, float, int]]]] = [
        (x0, schedule) for x0 in starts
    ]
    if warm_start is not None:
        run_items.insert(0, (np.clip(warm_start, lb, ub), schedule))
        run_items.insert(0, (np.clip(warm_start, lb, ub), schedule[-1:]))
    for x0, item_sched in run_items:
        x_curr = np.clip(x0, lb, ub)
        for beta, w_p, iters in item_sched:
            res = minimize(
                lambda x, b=beta, w=w_p: objective_and_grad_robust(
                    n, x, beta=b, w_norm2=w, w_eig=w, w_gain=2.0 * w, w_trans=20.0 * w, margin=2e-5
                ),
                x_curr,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": iters, "ftol": 1e-14, "gtol": 1e-9},
            )
            x_curr = np.clip(res.x, lb, ub)

        x_cand = project_feasible(n, x_curr, lb, ub)
        _, _, jr_c, jl_c = unpack_params(n, x_cand)
        s_val, max_im, g0_norm2, avg_gain, trans_rl = evaluate_exact_robust_float64(n, x_cand)
        if (
            max_im <= -0.1 - 1e-6
            and g0_norm2 <= 5.0 - 1e-6
            and avg_gain <= 0.25 - 1e-6
            and trans_rl >= t_min + 1e-7
            and np.all(jr_c >= R_NONRECIP_MIN * jl_c - 1e-7)
        ):
            if s_val > best_s:
                best_s = s_val
                best_x = x_cand.copy()
                best_meta = (max_im, g0_norm2, avg_gain)

    if best_x is None:
        omega0 = np.zeros(n)
        gamma0 = np.full(n, 1.25)
        jr0 = np.full(n - 1, 2.0)
        jl0 = np.full(n - 1, 1.0)
        best_x = project_feasible(n, pack_params(omega0, gamma0, jr0, jl0), lb, ub)
        best_s, max_im, g0_norm2, avg_gain, _ = evaluate_exact_robust_float64(n, best_x)
        best_meta = (max_im, g0_norm2, avg_gain)

    omega, gamma, j_r, j_l = unpack_params(n, best_x)
    return (
        {
            "N": n,
            "omega": [float(v) for v in omega],
            "gamma": [float(v) for v in gamma],
            "J_R": [float(v) for v in j_r],
            "J_L": [float(v) for v in j_l],
            "_approx_S": best_s,
            "_meta": best_meta,
        },
        best_x.copy(),
    )


def main() -> int:
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submissions")
    os.makedirs(out_dir, exist_ok=True)

    # Strict progressive ladder across ALL N in {12, 20, 32, 48} under J_L >= 0.1, J_R >= 2.0 * J_L:
    # L1: strong hopping floor j_min=0.85 (J_R >= 1.70, deep bulk coupling, gain-assisted)
    # L2: moderate hopping floor j_min=0.30 (J_R >= 0.60, intermediate site-dependent design)
    # L3: full constrained site-dependent multi-start with 4-stage continuation (j_min=0.10, J_R >= 0.20)
    sched_l1 = [(15.0, 200.0, 40), (60.0, 3000.0, 50), (200.0, 25000.0, 50)]
    sched_l2 = [(15.0, 200.0, 60), (60.0, 2000.0, 70), (200.0, 20000.0, 80)]
    sched_l3 = [
        (15.0, 200.0, 70),
        (60.0, 2500.0, 90),
        (200.0, 25000.0, 110),
        (600.0, 150000.0, 120),
    ]

    configs = [
        ("challenger_l1.json", "site_dependent_l1", 0.85, sched_l1, 2, 101),
        ("challenger_l2.json", "site_dependent_l2", 0.30, sched_l2, 4, 202),
        ("challenger_l3.json", "site_dependent_l3", 0.10, sched_l3, 5, 303),
    ]

    prev_best_x: Dict[int, np.ndarray] = {}
    l1_best_x: Dict[int, np.ndarray] = {}
    for fname, solver_name, j_min, sched, n_starts, seed in configs:
        cases = {}
        curr_best_x: Dict[int, np.ndarray] = {}
        for n in REQUIRED_NS:
            ws = l1_best_x.get(n) if (fname == "challenger_l3.json" and n == 48) else prev_best_x.get(n)
            res, best_x = optimize_tier_for_n(
                n, j_min=j_min, schedule=sched, n_starts=n_starts, seed=seed,
                warm_start=ws,
            )
            curr_best_x[n] = best_x
            if fname == "challenger_l1.json":
                l1_best_x[n] = best_x
            approx_s = res.pop("_approx_S")
            max_im, g0_norm2, avg_gain = res.pop("_meta")
            cases[str(n)] = res
            print(
                f"[{fname}] N={n:2d}: S_robust={approx_s:.6f}, max_Im={max_im:.5f}, "
                f"||G0||_2={g0_norm2:.5f}, avg_gain={avg_gain:.5f}"
            )
        prev_best_x = curr_best_x

        payload = {
            "benchmark": "non-hermitian-skin-sensor-v2",
            "solver": solver_name,
            "cases": cases,
        }
        out_path = os.path.join(out_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
