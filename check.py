#!/usr/bin/env python3
"""Standalone deterministic verifier for non-hermitian-skin-sensor-v2."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Tuple

import mpmath as mp
import numpy as np

REQUIRED_NS = [12, 20, 32, 48]
DELTA_STR = "1e-6"
MP_DPS = 50

# 9-scenario broadband + coupling-disorder grid
OMEGA_SHIFTS = [-0.05, 0.0, 0.05]
EPS_DISORDER = [0.0, 0.02, -0.02]

# Bounds & structural constraints
J_MIN, J_MAX = 0.1, 2.0
R_NONRECIP_MIN = 2.0
OMEGA_MAX = 5.0
GAMMA_MIN, GAMMA_MAX = -1.0, 4.0

# Constraints (enforced across all 9 scenarios)
AVG_GAIN_MAX = 0.25
MAX_IM_EIG_MAX = -0.1
G0_NORM2_MAX = 5.0
TOL = 1e-9

# Tier thresholds on min_S = min_{N in REQUIRED_NS} S_robust(N)
# Calibrated between uniform baseline (L0) and site-dependent challenger (L1..L3).
TIER_THRESHOLDS: List[Tuple[str, float]] = [
    ("L3", 33.2),
    ("L2", 31.3),
    ("L1", 29.0),
    ("L0", 13.5),
]


def build_h_scenario_numpy(case: Dict[str, Any], omega_shift: float, eps: float) -> np.ndarray:
    n = int(case["N"])
    omega = np.asarray(case["omega"], dtype=np.float64) - omega_shift
    gamma = np.asarray(case["gamma"], dtype=np.float64)
    j_r = np.asarray(case["J_R"], dtype=np.float64) * (1.0 + eps)
    j_l = np.asarray(case["J_L"], dtype=np.float64) * (1.0 - eps)

    h = np.zeros((n, n), dtype=np.complex128)
    np.fill_diagonal(h, omega - 1j * gamma)
    for k in range(n - 1):
        h[k + 1, k] = j_r[k]
        h[k, k + 1] = j_l[k]
    return h


def compute_exact_s_mpmath(case: Dict[str, Any], omega_shift: float, eps: float) -> float:
    mp.mp.dps = MP_DPS
    n = int(case["N"])
    omega = case["omega"]
    gamma = case["gamma"]
    j_r = case["J_R"]
    j_l = case["J_L"]

    w_shift_mp = mp.mpf(repr(float(omega_shift)))
    eps_mp = mp.mpf(repr(float(eps)))
    one = mp.mpf(1)

    h = mp.zeros(n, n)
    for k in range(n):
        h[k, k] = mp.mpc(mp.mpf(repr(float(omega[k]))) - w_shift_mp, -mp.mpf(repr(float(gamma[k]))))
    for k in range(n - 1):
        h[k + 1, k] = mp.mpf(repr(float(j_r[k]))) * (one + eps_mp)
        h[k, k + 1] = mp.mpf(repr(float(j_l[k]))) * (one - eps_mp)

    delta = mp.mpf(DELTA_STR)
    h_delta = h.copy()
    h_delta[0, n - 1] += delta
    h_delta[n - 1, 0] += delta

    g0 = (-h) ** -1
    g_delta = (-h_delta) ** -1
    diff = g_delta - g0

    frob_sq = mp.mpf(0)
    for i in range(n):
        for j in range(n):
            val = diff[i, j]
            frob_sq += val.real ** 2 + val.imag ** 2
    s_val = mp.sqrt(frob_sq) / delta
    return float(s_val)


def verify_case(n_expected: int, case: Dict[str, Any]) -> Dict[str, Any]:
    errors: List[str] = []
    if not isinstance(case, dict):
        return {"ok": False, "errors": [f"N={n_expected}: case must be an object"]}

    n = case.get("N")
    if n != n_expected:
        errors.append(f"Expected N={n_expected}, got {n}")
        return {"ok": False, "errors": errors}

    for key, exp_len in [("omega", n), ("gamma", n), ("J_R", n - 1), ("J_L", n - 1)]:
        arr = case.get(key)
        if not isinstance(arr, list) or len(arr) != exp_len:
            errors.append(f"N={n}: {key} must be a list of length {exp_len}")
            return {"ok": False, "errors": errors}
        if not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in arr):
            errors.append(f"N={n}: {key} contains non-finite or non-numeric values")
            return {"ok": False, "errors": errors}

    omega = np.asarray(case["omega"], dtype=np.float64)
    gamma = np.asarray(case["gamma"], dtype=np.float64)
    j_r = np.asarray(case["J_R"], dtype=np.float64)
    j_l = np.asarray(case["J_L"], dtype=np.float64)

    # Check bounds and nonreciprocity on every bond
    if np.any(j_r < J_MIN - TOL) or np.any(j_r > J_MAX + TOL):
        errors.append(f"N={n}: J_R out of bounds [{J_MIN}, {J_MAX}]")
    if np.any(j_l < J_MIN - TOL) or np.any(j_l > J_MAX + TOL):
        errors.append(f"N={n}: J_L out of bounds [{J_MIN}, {J_MAX}]")
    if np.any(j_r < R_NONRECIP_MIN * j_l - TOL):
        ratios = np.where(j_l > 0.0, j_r / np.where(j_l > 0.0, j_l, 1.0), np.inf)
        min_ratio = float(np.min(ratios))
        errors.append(
            f"N={n}: nonreciprocity violated (min J_R/J_L={min_ratio:.6f} < {R_NONRECIP_MIN})"
        )
    if np.any(np.abs(omega) > OMEGA_MAX + TOL):
        errors.append(f"N={n}: |omega| exceeds {OMEGA_MAX}")
    if np.any(gamma < GAMMA_MIN - TOL) or np.any(gamma > GAMMA_MAX + TOL):
        errors.append(f"N={n}: gamma out of bounds [{GAMMA_MIN}, {GAMMA_MAX}]")

    # Check avg_gain
    avg_gain = float(np.mean(np.maximum(0.0, -gamma)))
    if avg_gain > AVG_GAIN_MAX + TOL:
        errors.append(f"N={n}: avg_gain={avg_gain:.6f} > {AVG_GAIN_MAX}")

    # Check stability and ||G0||_2 across all 9 scenarios
    worst_max_im = -float("inf")
    worst_g0_norm2 = 0.0
    for w_shift in OMEGA_SHIFTS:
        for eps in EPS_DISORDER:
            h = build_h_scenario_numpy(case, w_shift, eps)
            eigs = np.linalg.eigvals(h)
            max_im = float(np.max(np.imag(eigs)))
            worst_max_im = max(worst_max_im, max_im)
            if max_im > MAX_IM_EIG_MAX + TOL:
                errors.append(f"N={n} (w={w_shift}, eps={eps}): max Im(eig(H))={max_im:.6f} > {MAX_IM_EIG_MAX}")

            try:
                g0_np = np.linalg.inv(-h)
                g0_norm2 = float(np.linalg.norm(g0_np, ord=2))
            except np.linalg.LinAlgError:
                g0_norm2 = float("inf")
                errors.append(f"N={n} (w={w_shift}, eps={eps}): H is singular")
            worst_g0_norm2 = max(worst_g0_norm2, g0_norm2)
            if g0_norm2 > G0_NORM2_MAX + TOL:
                errors.append(f"N={n} (w={w_shift}, eps={eps}): ||G0||_2={g0_norm2:.6f} > {G0_NORM2_MAX}")

    if errors:
        return {
            "ok": False,
            "N": n,
            "max_Im": worst_max_im,
            "g0_norm2": worst_g0_norm2,
            "avg_gain": avg_gain,
            "S": 0.0,
            "errors": errors,
        }

    # Exact mpmath (dps=50) evaluation across all 9 scenarios
    s_values = []
    for w_shift in OMEGA_SHIFTS:
        for eps in EPS_DISORDER:
            s_values.append(compute_exact_s_mpmath(case, w_shift, eps))
    s_robust = min(s_values)

    return {
        "ok": True,
        "N": n,
        "max_Im": worst_max_im,
        "g0_norm2": worst_g0_norm2,
        "avg_gain": avg_gain,
        "S": s_robust,
        "errors": [],
    }


def assign_tier(min_s: float, all_ok: bool) -> str:
    if not all_ok:
        return "FAIL"
    for tier_name, thresh in TIER_THRESHOLDS:
        if min_s >= thresh:
            return tier_name
    return "FAIL"


def verify_submission(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = data.get("cases")
    if not isinstance(cases, dict):
        return {
            "path": path,
            "ok": False,
            "tier": "FAIL",
            "min_S": 0.0,
            "results": [],
            "errors": ["Missing 'cases' object in submission JSON"],
        }

    results: List[Dict[str, Any]] = []
    all_errors: List[str] = []
    for n in REQUIRED_NS:
        key = str(n)
        if key not in cases:
            err = f"Missing required case N={n}"
            all_errors.append(err)
            results.append({"ok": False, "N": n, "errors": [err]})
            continue
        res = verify_case(n, cases[key])
        results.append(res)
        if not res["ok"]:
            all_errors.extend(res["errors"])

    all_ok = len(all_errors) == 0 and all(r.get("ok", False) for r in results)
    min_s = min((r["S"] for r in results if r.get("ok", False)), default=0.0) if all_ok else 0.0
    tier = assign_tier(min_s, all_ok)

    return {
        "path": path,
        "ok": all_ok and tier != "FAIL",
        "tier": tier,
        "min_S": min_s,
        "results": results,
        "errors": all_errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify non-hermitian-skin-sensor-v2 submissions.")
    parser.add_argument("submissions", nargs="+", help="Path(s) to submission JSON files.")
    parser.add_argument("--json", action="store_true", help="Output JSON summary.")
    args = parser.parse_args()

    all_summaries = []
    any_failed = False

    for path in args.submissions:
        summary = verify_submission(path)
        all_summaries.append(summary)
        if not summary["ok"]:
            any_failed = True

    if args.json:
        print(json.dumps(all_summaries, indent=2))
        return 1 if any_failed else 0

    header = f"{'Submission':<32} {'N':>3} {'max_Im':>10} {'||G0||_2':>10} {'avg_gain':>10} {'S_robust':>12} {'TIER':>6}"
    print(header)
    print("-" * len(header))
    for summary in all_summaries:
        name = os.path.basename(summary["path"])
        tier = summary["tier"]
        for r in summary["results"]:
            if "S" in r:
                print(
                    f"{name:<32} {r['N']:>3} {r['max_Im']:>10.5f} {r['g0_norm2']:>10.5f} "
                    f"{r['avg_gain']:>10.5f} {r['S']:>12.5f} {tier:>6}"
                )
            else:
                print(f"{name:<32} {r['N']:>3} {'ERROR':>10} {'-':>10} {'-':>10} {'-':>12} {'FAIL':>6}")
        if summary["errors"]:
            for err in summary["errors"]:
                print(f"  [ERROR] {err}", file=sys.stderr)
        print("-" * len(header))

    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
