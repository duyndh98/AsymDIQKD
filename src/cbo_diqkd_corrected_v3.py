#!/usr/bin/env python3
"""
Corrected CBO experiments for asymmetric-CHSH DI-QKD.

Basis in Woodhead-Acin-Pironio (Quantum 2021):
  g_{q,alpha}(s) = 1 + phi(sqrt((1-2q)^2 + 4q(1-q)(s^2/4 - alpha^2)))
                     - phi(sqrt(s^2/4 - alpha^2)).

Important correction/clarification:
  In Python, `s * s / 4.0 - a * a` already means `(s**2)/4 - alpha**2`.
  This script nevertheless writes the expression explicitly as
      overlap_sq = (s ** 2) / 4.0 - (a ** 2)
  to avoid ambiguity. Do NOT change it to `s*s/(4-a*a)` or similar.

Finite-key note:
  This script includes a finite-key *proxy* only for testing the CBO workflow.
  It is not an EAT-certified finite-key security implementation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import brentq
from scipy.stats import norm
from scipy.optimize import minimize_scalar

# -------------------------
# Entropy utilities
# -------------------------

def phi(x: float) -> float:
    """phi(x) = h((1+x)/2), Eq. (3) in the paper. Domain: x in [-1,1]."""
    x = float(x)
    if x <= -1.0:
        return 0.0
    if x >= 1.0:
        return 0.0
    return 1.0 - 0.5 * (1.0 + x) * math.log2(1.0 + x) - 0.5 * (1.0 - x) * math.log2(1.0 - x)


def h_binary(p: float) -> float:
    """Binary entropy h(p)."""
    p = float(p)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


# -------------------------
# Asymmetric-CHSH functions
# -------------------------

def classical_bound(alpha: float) -> float:
    """C_alpha, Eq. (24)."""
    a = abs(float(alpha))
    return 2.0 * a if a >= 1.0 else 2.0


def quantum_bound(alpha: float) -> float:
    """Q_alpha, Eq. (24)."""
    a = abs(float(alpha))
    return 2.0 * math.sqrt(1.0 + a * a)


def g_q_alpha(s: float, alpha: float, q: float) -> float:
    """Equation (23)/(27): explicit-attack entropy curve g_{q,alpha}(s).

    Correct term:
        overlap_sq = s^2/4 - alpha^2.
    """
    s = float(abs(s))
    a = float(abs(alpha))
    q = float(q)
    if not (0.0 <= q <= 1.0):
        return float("nan")

    # THIS IS THE IMPORTANT EXPRESSION: (s^2)/4 - alpha^2
    overlap_sq = (s ** 2) / 4.0 - (a ** 2)
    if overlap_sq < -1e-12:
        return float("nan")
    overlap_sq = max(0.0, overlap_sq)

    first_radicand = ((1.0 - 2.0 * q) ** 2) + 4.0 * q * (1.0 - q) * overlap_sq
    if first_radicand < -1e-12:
        return float("nan")
    first_radicand = max(0.0, first_radicand)

    return 1.0 + phi(math.sqrt(first_radicand)) - phi(math.sqrt(overlap_sq))


def numerical_derivative(fun: Callable[[float], float], x: float, rel_step: float = 1e-6) -> float:
    h = max(1e-7, rel_step * max(1.0, abs(x)))
    return (fun(x + h) - fun(x - h)) / (2.0 * h)


_s_star_cache = {}


def s_star(alpha: float, q: float) -> float:
    """Root of Eq. (29) in the interval Eq. (30), for |alpha|<1."""
    a = abs(float(alpha))
    q = float(q)
    if a >= 1.0:
        return quantum_bound(a)
    key = (round(a, 12), round(q, 12))
    if key in _s_star_cache:
        return _s_star_cache[key]

    lo = 2.0 * math.sqrt(max(0.0, 1.0 + a * a - a ** 4))
    hi = quantum_bound(a)
    hq = h_binary(q)

    def tangent_eq(s: float) -> float:
        gp = numerical_derivative(lambda z: g_q_alpha(z, a, q), s)
        return hq + gp * (s - 2.0) - g_q_alpha(s, a, q)

    xs = np.linspace(lo + 1e-8, hi - 1e-8, 800)
    vals = np.array([tangent_eq(x) for x in xs])
    root = None
    for i in range(len(xs) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] <= 0:
            root = brentq(tangent_eq, xs[i], xs[i + 1], xtol=1e-12, maxiter=200)
            break
    if root is None:
        root = float(xs[int(np.nanargmin(np.abs(vals)))])
    _s_star_cache[key] = root
    return root


def gbar_q_alpha(s: float, alpha: float, q: float) -> float:
    """Convexified device-independent bound, Eq. (28)."""
    s_abs = abs(float(s))
    a = abs(float(alpha))
    c = classical_bound(a)
    qmax = quantum_bound(a)

    if s_abs < c - 1e-12: # m_Bell
        return 0.0
    if s_abs > qmax + 1e-8:
        return float("nan")

    if a >= 1.0:
        val = g_q_alpha(s_abs, a, q)
    else:
        ss = s_star(a, q)
        if s_abs >= ss:
            val = g_q_alpha(s_abs, a, q)
        else:
            slope = numerical_derivative(lambda z: g_q_alpha(z, a, q), ss)
            val = h_binary(q) + slope * (s_abs - 2.0)
    if not np.isfinite(val):
        return float("nan")
    return float(np.clip(val, 0.0, 1.0))


# -------------------------
# Protocol objectives
# -------------------------

def s_alpha_depolarising(alpha: float, delta: float, bob_optimised: bool = False) -> float:
    """Eq. (120) or Eq. (122) for the depolarising model."""
    if bob_optimised:
        return 2.0 * math.sqrt(1.0 + alpha * alpha) * (1.0 - 2.0 * delta)
    return math.sqrt(2.0) * (1.0 + alpha) * (1.0 - 2.0 * delta)


def rate_depolarising(alpha: float, q: float, delta: float, bob_optimised: bool = False) -> float:
    """Asymptotic lower bound, Eq. (121), with optional Bob-optimised S_alpha from Eq. (122)."""
    if not (0.0 <= q <= 0.5) or not (0.0 <= delta <= 0.5):
        return 0.0
    s_alpha = s_alpha_depolarising(alpha, delta, bob_optimised)
    h_e = gbar_q_alpha(s_alpha, alpha, q)
    if not np.isfinite(h_e):
        return 0.0
    delta_q = q + (1.0 - 2.0 * q) * delta
    return max(0.0, h_e - h_binary(delta_q))


def finite_key_proxy(rate: float, n_total: int, p_key: float, eps_sec: float, penalty_scale: float = 1.0) -> float:
    """Numerical proxy only; replace by EAT_KeyLength for certified finite-key analysis."""
    if rate <= 0.0 or not (0.0 < p_key < 1.0):
        return 0.0
    n_key = n_total * p_key
    penalty = penalty_scale * math.sqrt(max(1.0, math.log(1.0 / eps_sec)) / max(1.0, n_key))
    return max(0.0, n_key * max(0.0, rate - penalty))


# -------------------------
# Lightweight GP-CBO
# -------------------------

@dataclass
class BOResult:
    x_best: np.ndarray
    y_best: float
    trace: pd.DataFrame


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, length_scale: float | np.ndarray = 0.25) -> np.ndarray:
    X1 = np.atleast_2d(X1)
    X2 = np.atleast_2d(X2)
    ls = np.asarray(length_scale, dtype=float)
    if ls.ndim == 0:
        ls = np.full(X1.shape[1], float(ls))
    X1s = X1 / ls
    X2s = X2 / ls
    sq = np.sum(X1s**2, axis=1)[:, None] + np.sum(X2s**2, axis=1)[None, :] - 2.0 * X1s @ X2s.T
    return np.exp(-0.5 * np.maximum(sq, 0.0))


def gp_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, noise: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train))
    if y_std < 1e-12:
        y_std = 1.0
    y_norm = (y_train - y_mean) / y_std
    ls = max(0.12, 0.35 / math.sqrt(X_train.shape[1]))
    K = rbf_kernel(X_train, X_train, ls) + noise * np.eye(len(X_train))
    Ks = rbf_kernel(X_train, X_test, ls)
    try:
        L = np.linalg.cholesky(K + 1e-10 * np.eye(len(X_train)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_norm))
        mu = Ks.T @ alpha
        v = np.linalg.solve(L, Ks)
        var = np.maximum(1.0 - np.sum(v * v, axis=0), 1e-12)
    except np.linalg.LinAlgError:
        Ki = np.linalg.pinv(K)
        mu = Ks.T @ Ki @ y_norm
        var = np.maximum(1.0 - np.sum(Ks * (Ki @ Ks), axis=0), 1e-12)
    return y_mean + y_std * mu, y_std * np.sqrt(var)


def expected_improvement(mu: np.ndarray, std: np.ndarray, y_best: float, xi: float = 1e-5) -> np.ndarray:
    std = np.maximum(std, 1e-12)
    imp = mu - y_best - xi
    z = imp / std
    return imp * norm.cdf(z) + std * norm.pdf(z)


def bayes_opt(objective: Callable[[np.ndarray], float], bounds: List[Tuple[float, float]], n_init: int, n_iter: int, n_candidates: int, seed: int) -> BOResult:
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    d = len(bounds)

    def sample(n: int) -> np.ndarray:
        return lo + rng.random((n, d)) * (hi - lo)

    X = sample(n_init)
    y = np.array([objective(x) for x in X], dtype=float)
    y = np.nan_to_num(y, nan=0.0, neginf=0.0, posinf=0.0)
    rows = []
    for i in range(n_init):
        rows.append({"iter": i + 1, "y": y[i], "best_y": float(np.max(y[:i+1])), **{f"x{j}": X[i, j] for j in range(d)}})

    for t in range(n_init, n_init + n_iter):
        Xs = (X - lo) / (hi - lo)
        C = sample(n_candidates)
        Cs = (C - lo) / (hi - lo)
        mu, std = gp_predict(Xs, y, Cs)
        ei = expected_improvement(mu, std, float(np.max(y)))
        x_next = C[int(np.argmax(ei))]
        y_next = float(objective(x_next))
        if not np.isfinite(y_next):
            y_next = 0.0
        X = np.vstack([X, x_next])
        y = np.append(y, y_next)
        rows.append({"iter": t + 1, "y": y_next, "best_y": float(np.max(y)), **{f"x{j}": x_next[j] for j in range(d)}})
    idx = int(np.argmax(y))
    return BOResult(X[idx], float(y[idx]), pd.DataFrame(rows))


# -------------------------
# Figure-2 style comparison helpers
# -------------------------

def entropy_bound_from_chsh_s(S: float, alpha: float, q: float = 0.0) -> float:
    """
    Reproduce the setting of Eq. (31) / Figure 2 in the paper:
        <A1B1> + <A1B2> = <A2B1> - <A2B2> = S/2
    Under this constraint,
        S_alpha = alpha*(S/2) + (S/2) = ((1 + alpha)/2) * S.
    """
    S_alpha = 0.5 * (1.0 + float(alpha)) * float(S)
    return gbar_q_alpha(S_alpha, float(alpha), float(q))


def optimise_alpha_for_chsh_s(S: float, q: float = 0.0, alpha_lo: float = 0.70, alpha_hi: float = 1.25) -> tuple[float, float]:
    """
    Find alpha_opt(S) for the Figure-2 style comparison curve.
    A dense deterministic scan is used instead of a pure local optimiser so that
    ties near the boundary are handled stably; when several alpha values attain
    the same maximum up to numerical tolerance, we pick the one closest to 1.
    This reproduces the qualitative behaviour reported in the paper.
    """
    alpha_grid = np.linspace(alpha_lo, alpha_hi, 101)
    vals = np.array([entropy_bound_from_chsh_s(S, a, q=q) for a in alpha_grid], dtype=float)
    vals[~np.isfinite(vals)] = -np.inf
    vmax = float(np.max(vals))
    if not np.isfinite(vmax):
        return 1.0, float('nan')
    tol = 1e-8
    idxs = np.where(np.abs(vals - vmax) <= tol)[0]
    if len(idxs) == 0:
        idx = int(np.argmax(vals))
    else:
        cand_alphas = alpha_grid[idxs]
        idx = int(idxs[np.argmin(np.abs(cand_alphas - 1.0))])

    alpha_best = float(alpha_grid[idx])
    bound_best = float(vals[idx])
    return alpha_best, bound_best


def fig4_alpha_comparison(out_dir: str, q: float = 0.0, alpha_fixed: float = 0.9):
    """
    New comparison figure requested by the user:
    compare alpha_opt, fixed alpha=0.9, and baseline alpha=1
    in the same style as Figure 2 of the paper.
    """
    S_grid = np.linspace(2.0, 2.0 * math.sqrt(2.0), 90)
    rows = []
    for S in S_grid:
        alpha_opt, h_opt = optimise_alpha_for_chsh_s(float(S), q=q, alpha_lo=0.70, alpha_hi=1.25)
        h_09 = entropy_bound_from_chsh_s(float(S), alpha_fixed, q=q)
        h_10 = entropy_bound_from_chsh_s(float(S), 1.0, q=q)
        rows.append({
            'S': float(S),
            'H_alpha_opt': float(h_opt),
            'alpha_opt': float(alpha_opt),
            'H_alpha_0p9': float(h_09),
            'H_alpha_1': float(h_10),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'fig4_alpha_comparison_data.csv'), index=False)

    fig, axes = plt.subplots(2, 1, figsize=(7.4, 7.0), sharex=True)
    ax = axes[0]
    ax.plot(df['S'], df['H_alpha_opt'], linewidth=2.2, label=r'$\alpha=\alpha_{opt}$')
    ax.plot(df['S'], df['H_alpha_0p9'], linestyle='-.', linewidth=1.8, label=r'$\alpha=0.9$')
    ax.plot(df['S'], df['H_alpha_1'], linestyle='--', linewidth=1.8, label=r'baseline $\alpha=1$')
    ax.set_ylabel(r'$H(A_1|E)$ lower bound')
    ax.set_title(r'Figure 4 - Comparison of $\alpha_{opt}$, fixed $\alpha=0.9$, and baseline $\alpha=1$')
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax2 = axes[1]
    ax2.plot(df['S'], df['alpha_opt'], linewidth=2.0, label=r'$\alpha_{opt}(S)$')
    ax2.axhline(0.9, linestyle='-.', linewidth=1.5, label=r'$\alpha=0.9$')
    ax2.axhline(1.0, linestyle='--', linewidth=1.5, label=r'$\alpha=1$')
    ax2.set_xlabel(r'CHSH expectation value $S$')
    ax2.set_ylabel(r'$\alpha$')
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=3, fontsize=9)
    fig.tight_layout()

    summary = {
        'q': float(q),
        'alpha_fixed': float(alpha_fixed),
        'alpha_opt_min': float(df['alpha_opt'].min()),
        'alpha_opt_max': float(df['alpha_opt'].max()),
        'alpha_opt_at_S_2': float(df.iloc[0]['alpha_opt']),
        'alpha_opt_at_S_2sqrt2': float(df.iloc[-1]['alpha_opt']),
    }
    return fig, df, summary

# -------------------------
# Figures
# -------------------------

def fig1_alpha_cbo(out_dir: str, delta: float, q_fixed: float, seed: int, n_iter: int):
    def obj(x: np.ndarray) -> float:
        return rate_depolarising(float(x[0]), q_fixed, delta, bob_optimised=False)

    res = bayes_opt(obj, [(0.70, 1.20)], n_init=6, n_iter=n_iter, n_candidates=1500, seed=seed)
    trace = res.trace.copy()
    trace["alpha"] = trace["x0"]

    alpha_grid = np.linspace(0.70, 1.20, 600)
    rate_grid = np.array([obj(np.array([a])) for a in alpha_grid])

    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.4))
    axes[0].plot(alpha_grid, rate_grid, label="True objective curve")
    axes[0].scatter(trace["alpha"], trace["y"], s=28, label="CBO evaluations")
    axes[0].axvline(float(res.x_best[0]), linestyle="--", label=rf"best $\alpha={float(res.x_best[0]):.4f}$")
    axes[0].set_xlabel(r"$\alpha$")
    axes[0].set_ylabel(r"asymptotic lower-bound rate $r$")
    axes[0].set_title(rf"Figure 1 - CBO search for $\alpha_{{opt}}$; $\delta={100*delta:.2f}\%$, $q={q_fixed}$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(trace["iter"], trace["best_y"], linewidth=2, label="best rate so far")
    axes[1].scatter(trace["iter"], trace["y"], s=24, label="evaluated rate")
    axes[1].set_xlabel("CBO iteration")
    axes[1].set_ylabel("rate")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    trace.to_csv(os.path.join(out_dir, "fig1_alpha_cbo_trace.csv"), index=False)
    return fig, trace, {"alpha_best": float(res.x_best[0]), "rate_best": float(res.y_best), "delta": delta, "q_fixed": q_fixed}

def random_search(objective: Callable[[np.ndarray], float],
                  bounds: List[Tuple[float, float]],
                  n_evals: int,
                  seed: int) -> BOResult:
    rng = np.random.default_rng(seed)

    lower = np.array([b[0] for b in bounds], dtype=float)
    upper = np.array([b[1] for b in bounds], dtype=float)

    X = lower + rng.random((n_evals, len(bounds))) * (upper - lower)
    y = np.array([objective(x) for x in X], dtype=float)

    best_idx = int(np.argmax(y))

    trace = pd.DataFrame({
        "iter": np.arange(1, n_evals + 1),
        "y": y,
        "best_y": np.maximum.accumulate(y),
        **{f"x{j}": X[:, j] for j in range(len(bounds))},
    })

    return BOResult(X[best_idx], float(y[best_idx]), trace)

def fig2_multi_param_cbo(out_dir: str, delta: float, seed: int, n_iter: int, n_total: int, eps_sec: float):
    # x = alpha, q, p_key. Bob setting is kept diagonal as in Eq. (120); use --bob-optimised in curves if desired.
    def obj(x: np.ndarray) -> float:
        alpha, q, p_key = map(float, x)
        r = rate_depolarising(alpha, q, delta, bob_optimised=False)
        return finite_key_proxy(r, n_total=n_total, p_key=p_key, eps_sec=eps_sec, penalty_scale=1.0)

    bounds = [(0.70, 1.20), (0.0, 0.49), (0.50, 0.98)]
    res = bayes_opt(obj, bounds, n_init=10, n_iter=n_iter, n_candidates=1800, seed=seed)

    # Random Search: same objective and same evaluation budget as CBO
    random_res = random_search(
        obj,
        bounds,
        n_evals=10 + n_iter,
        seed=seed + 1
    )

    trace = res.trace.copy()
    trace["alpha"] = trace["x0"]
    trace["q"] = trace["x1"]
    trace["p_key"] = trace["x2"]
    trace.to_csv(os.path.join(out_dir, "fig2_multi_param_cbo_trace.csv"), index=False)

    fig, axes = plt.subplots(3, 1, figsize=(7.4, 9.2), sharex=True)
    axes[0].plot(trace["iter"], trace["best_y"], linewidth=2, label="CBO best finite-key proxy")
    axes[0].scatter(trace["iter"], trace["y"], s=22, label="CBO evaluated candidates")

    random_trace = random_res.trace
    axes[0].plot(
        random_trace["iter"],
        random_trace["best_y"],
        linewidth=2,
        linestyle="--",
        label="RS best finite-key proxy"
    )

    axes[0].scatter(
        random_trace["iter"],
        random_trace["y"],
        s=22,
        marker="x",
        label="RS evaluated candidates"
    )

    axes[0].set_ylabel("proxy key length")
    #axes[0].set_title(rf"Figure 2 - Multi-parameter CBO: $x=(\alpha,q,p_{{key}})$; $\delta={100*delta:.2f}\%$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(trace["iter"], trace["alpha"], label=r"$\alpha$")
    axes[1].plot(trace["iter"], trace["q"], label=r"$q$")
    axes[1].plot(trace["iter"], trace["p_key"], label=r"$p_{key}$")
    axes[1].set_xlabel("CBO iteration")
    axes[1].set_ylabel("CBO candidate value")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(ncol=3)

    axes[2].plot(random_trace["iter"], random_trace["x0"], label=r"$\alpha$")
    axes[2].plot(random_trace["iter"], random_trace["x1"], label=r"$q$")
    axes[2].plot(random_trace["iter"], random_trace["x2"], label=r"$p_{key}$")
    axes[2].set_xlabel("RS iteration")
    axes[2].set_ylabel("RS candidate value")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(ncol=3)

    axes[0].text(0.01, 0.95, "(a)", transform=axes[0].transAxes,
             fontsize=12, fontweight="light", va="top")

    axes[1].text(0.01, 0.95, "(b)", transform=axes[1].transAxes,
                fontsize=12, fontweight="light", va="top")

    axes[2].text(0.01, 0.95, "(c)", transform=axes[2].transAxes,
                fontsize=12, fontweight="light", va="top")

    fig.tight_layout()

    best = {"alpha": float(res.x_best[0]), "q": float(res.x_best[1]), "p_key": float(res.x_best[2]), "proxy_key_length": float(res.y_best), "delta": delta}

    print("\n=== CBO vs Random Search ===")
    print(f"CBO best proxy key length    : {res.y_best:.3f} bits")
    print(f"Random best proxy key length : {random_res.y_best:.3f} bits")
    print(f"CBO alpha                    : {res.x_best[0]:.6f}")
    print(f"CBO q                        : {res.x_best[1]:.6f}")
    print(f"CBO p_key                    : {res.x_best[2]:.6f}")
    print(f"Random alpha                 : {random_res.x_best[0]:.6f}")
    print(f"Random q                     : {random_res.x_best[1]:.6f}")
    print(f"Random p_key                 : {random_res.x_best[2]:.6f}")

    improvement = 100 * (res.y_best - random_res.y_best) / random_res.y_best
    print(f"CBO improvement              : {improvement:.2f}%")
    print(f"Evaluation budget            : {10 + n_iter} per method")
    print("==============================\n")

    return fig, trace, best


def fig3_rate_curves(out_dir: str):
    deltas = np.linspace(0.0, 0.095, 70)
    rows = []
    alpha_grid = np.linspace(0.70, 1.25, 151)
    # Fast diagnostic curve: compare no preprocessing and near-maximal preprocessing.
    # This keeps the figure reproducible and avoids a large nested optimisation.
    q_grid = np.array([0.0, 0.49])
    for delta in deltas:
        base = rate_depolarising(1.0, 0.0, float(delta), bob_optimised=False)
        best = 0.0
        best_a = 1.0
        best_q = 0.0
        for a in alpha_grid:
            for q in q_grid:
                r = rate_depolarising(float(a), float(q), float(delta), bob_optimised=False)
                if r > best:
                    best = r
                    best_a = float(a)
                    best_q = float(q)
        rows.append({"delta": float(delta), "rate_chsh": base, "rate_opt_grid": best, "alpha_opt_grid": best_a, "q_opt_grid": best_q})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "fig3_rate_curves_data.csv"), index=False)

    fig, ax1 = plt.subplots(figsize=(7.4, 4.8))
    ax1.plot(100 * df["delta"], df["rate_chsh"], linestyle="--", label=r"baseline: $\alpha=1,q=0$")
    ax1.plot(100 * df["delta"], df["rate_opt_grid"], linewidth=2, label=r"optimised over $(\alpha,q)$")
    ax1.set_xlabel(r"channel error rate $\delta$ (%)")
    ax1.set_ylabel(r"asymptotic lower-bound rate $r$")
    ax1.set_title("Figure 3 - Robustness curve under depolarising noise")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")
    fig.tight_layout()
    return fig, df


def chsh_s_from_delta(delta: float) -> float:
    """Standard CHSH value under the depolarising model, from Eq. (120) with alpha=1."""
    return 2.0 * math.sqrt(2.0) * (1.0 - 2.0 * float(delta))


def fig5_entropy_bo_advantage(out_dir: str, q_examples: tuple[float, float] = (0.0, 0.25), delta_max: float = 0.10):
    """Composite figure showing how the entropy bound changes with S_CHSH, q, and depolarising noise."""
    q1, q2 = q_examples
    S_grid = np.linspace(2.0, 2.0 * math.sqrt(2.0), 50)

    def build_curve(q_val: float) -> pd.DataFrame:
        rows = []
        for S in S_grid:
            aopt, hopt = optimise_alpha_for_chsh_s(float(S), q=q_val, alpha_lo=0.70, alpha_hi=1.25)
            h09 = entropy_bound_from_chsh_s(float(S), 0.9, q=q_val)
            h10 = entropy_bound_from_chsh_s(float(S), 1.0, q=q_val)
            rows.append({
                'S': float(S),
                'q': float(q_val),
                'alpha_opt': float(aopt),
                'H_opt': float(hopt),
                'H_alpha_0p9': float(h09),
                'H_alpha_1': float(h10),
            })
        return pd.DataFrame(rows)

    df_q1 = build_curve(float(q1))
    df_q2 = build_curve(float(q2))

    delta_grid = np.linspace(0.0, float(delta_max), 25)
    q_grid = np.linspace(0.0, 0.49, 20)
    gain_vs_1 = np.zeros((len(q_grid), len(delta_grid)))
    gain_vs_09 = np.zeros((len(q_grid), len(delta_grid)))
    alpha_opt_grid = np.zeros((len(q_grid), len(delta_grid)))

    heat_rows = []
    for iq, qv in enumerate(q_grid):
        for idl, dv in enumerate(delta_grid):
            S = chsh_s_from_delta(float(dv))
            aopt, hopt = optimise_alpha_for_chsh_s(float(S), q=float(qv), alpha_lo=0.70, alpha_hi=1.25)
            h1 = entropy_bound_from_chsh_s(float(S), 1.0, q=float(qv))
            h09 = entropy_bound_from_chsh_s(float(S), 0.9, q=float(qv))
            gain_vs_1[iq, idl] = hopt - h1
            gain_vs_09[iq, idl] = hopt - h09
            alpha_opt_grid[iq, idl] = aopt
            heat_rows.append({
                'delta': float(dv), 'q': float(qv), 'S': float(S), 'alpha_opt': float(aopt),
                'H_opt': float(hopt), 'H_alpha_1': float(h1), 'H_alpha_0p9': float(h09),
                'gain_vs_1': float(hopt - h1), 'gain_vs_09': float(hopt - h09)
            })

    heat_df = pd.DataFrame(heat_rows)
    heat_df.to_csv(os.path.join(out_dir, 'fig5_entropy_bo_advantage_data.csv'), index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))

    ax = axes[0, 0]
    ax.plot(df_q1['S'], df_q1['H_opt'], linewidth=2.2, label=r'$\alpha=\alpha_{opt}$')
    ax.plot(df_q1['S'], df_q1['H_alpha_0p9'], linestyle='-.', linewidth=1.8, label=r'$\alpha=0.9$')
    ax.plot(df_q1['S'], df_q1['H_alpha_1'], linestyle='--', linewidth=1.8, label=r'$\alpha=1$')
    ax.set_title(rf'(a) $H(A|E)$ vs $S_{{CHSH}}$ at $q={q1}$')
    ax.set_ylabel(r'$H(A|E)$ lower bound')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    ax.plot(df_q2['S'], df_q2['H_opt'], linewidth=2.2, label=r'$\alpha=\alpha_{opt}$')
    ax.plot(df_q2['S'], df_q2['H_alpha_0p9'], linestyle='-.', linewidth=1.8, label=r'$\alpha=0.9$')
    ax.plot(df_q2['S'], df_q2['H_alpha_1'], linestyle='--', linewidth=1.8, label=r'$\alpha=1$')
    ax.set_title(rf'(b) $H(A|E)$ vs $S_{{CHSH}}$ at $q={q2}$')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    extent = [100.0 * float(delta_grid[0]), 100.0 * float(delta_grid[-1]), float(q_grid[0]), float(q_grid[-1])]
    ax = axes[1, 0]
    im1 = ax.imshow(gain_vs_1, origin='lower', aspect='auto', extent=extent)
    ax.set_title(r'(c) Gain: $H(\alpha_{opt}) - H(\alpha=1)$')
    ax.set_xlabel(r'depolarising error $\delta$ (%)')
    ax.set_ylabel(r'noise preprocessing $q$')
    fig.colorbar(im1, ax=ax, shrink=0.85)

    ax = axes[1, 1]
    im2 = ax.imshow(gain_vs_09, origin='lower', aspect='auto', extent=extent)
    ax.set_title(r'(d) Gain: $H(\alpha_{opt}) - H(\alpha=0.9)$')
    ax.set_xlabel(r'depolarising error $\delta$ (%)')
    fig.colorbar(im2, ax=ax, shrink=0.85)

    #fig.suptitle('Figure 5 - Entropy advantage of CBO-selected alpha over fixed baselines', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])

    summary = {
        'q_examples': [float(q1), float(q2)],
        'delta_max': float(delta_max),
        'max_gain_vs_1': float(np.max(gain_vs_1)),
        'max_gain_vs_09': float(np.max(gain_vs_09)),
        'mean_gain_vs_1': float(np.mean(gain_vs_1)),
        'mean_gain_vs_09': float(np.mean(gain_vs_09)),
        'alpha_opt_min_heatmap': float(np.min(alpha_opt_grid)),
        'alpha_opt_max_heatmap': float(np.max(alpha_opt_grid)),
    }
    return fig, {'q_curve_1': df_q1, 'q_curve_2': df_q2, 'heatmap': heat_df}, summary


def save_fig(fig, out_dir: str, name: str):
    png = os.path.join(out_dir, name + ".png")
    pdf = os.path.join(out_dir, name + ".pdf")
    fig.savefig(png, dpi=240, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return png, pdf


# -------------------------
# Validation
# -------------------------

def run_validation() -> dict:
    alpha = 0.9
    q = 0.0
    Q = quantum_bound(alpha)
    ss = s_star(alpha, q)
    values = {
        "g_0_0p9_at_2": g_q_alpha(2.0, alpha, q),
        "gbar_0_0p9_at_2": gbar_q_alpha(2.0, alpha, q),
        "s_star_0_0p9": ss,
        "Q_0p9": Q,
        "gbar_0_0p9_at_Q": gbar_q_alpha(Q, alpha, q),
        "chsh_alpha1_S2sqrt2": gbar_q_alpha(2.0 * math.sqrt(2.0), 1.0, 0.0),
    }
    checks = [
        abs(values["g_0_0p9_at_2"] - 0.1417641247) < 1e-5,
        abs(values["gbar_0_0p9_at_2"] - 0.0) < 1e-9,
        abs(values["s_star_0_0p9"] - 2.4634) < 5e-4,
        abs(values["gbar_0_0p9_at_Q"] - 1.0) < 1e-8,
        abs(values["chsh_alpha1_S2sqrt2"] - 1.0) < 1e-8,
    ]
    values["all_checks_passed"] = bool(all(checks))
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cbo_diqkd_corrected_results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delta", type=float, default=0.06, help="depolarising channel error rate used in CBO figures")
    ap.add_argument("--q-fixed", type=float, default=0.0, help="q fixed in Figure 1 alpha-only CBO")
    ap.add_argument("--bo-iter-alpha", type=int, default=24)
    ap.add_argument("--bo-iter-multi", type=int, default=42)
    ap.add_argument("--n-total", type=int, default=1_000_000)
    ap.add_argument("--eps-sec", type=float, default=1e-10)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    validation = run_validation()
    with open(os.path.join(args.out, "validation_g_functions.json"), "w", encoding="utf-8") as f:
        json.dump(validation, f, indent=2)
    if not validation["all_checks_passed"]:
        raise RuntimeError("Validation failed. Inspect validation_g_functions.json")

    fig1, trace1, best1 = fig1_alpha_cbo(args.out, args.delta, args.q_fixed, args.seed, args.bo_iter_alpha)
    fig2, trace2, best2 = fig2_multi_param_cbo(args.out, args.delta, args.seed + 1000, args.bo_iter_multi, args.n_total, args.eps_sec)
    fig3, df3 = fig3_rate_curves(args.out)
    fig4, df4, best4 = fig4_alpha_comparison(args.out, q=0.0, alpha_fixed=0.9)
    fig5, df5, best5 = fig5_entropy_bo_advantage(args.out, q_examples=(0.0, 0.25), delta_max=0.10)

    save_fig(fig1, args.out, "fig1_cbo_alpha_opt")
    save_fig(fig2, args.out, "fig2_cbo_multi_param")
    save_fig(fig3, args.out, "fig3_rate_curves")
    save_fig(fig4, args.out, "fig4_alpha_comparison")
    save_fig(fig5, args.out, "fig5_entropy_bo_advantage")

    best = {"fig1_alpha_only": best1, "fig2_multi_param": best2, "fig4_alpha_comparison": best4, "fig5_entropy_bo_advantage": best5, "validation": validation}
    with open(os.path.join(args.out, "best_results.json"), "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)

    report = os.path.join(args.out, "cbo_diqkd_corrected_report.pdf")
    with PdfPages(report) as pdf:
        pdf.savefig(fig1, bbox_inches="tight")
        pdf.savefig(fig2, bbox_inches="tight")
        pdf.savefig(fig3, bbox_inches="tight")
        pdf.savefig(fig4, bbox_inches="tight")
        pdf.savefig(fig5, bbox_inches="tight")
    plt.close("all")

    readme = f"""# Corrected CBO-DIQKD code

The function g_q_alpha uses the corrected/explicit term:

    overlap_sq = (s ** 2) / 4.0 - (abs(alpha) ** 2)

This is the Python form of s^2/4 - alpha^2 in Eq. (23)/(27) of Woodhead-Acin-Pironio.

Validation values:
{json.dumps(validation, indent=2)}

Generated figures:
- fig1_cbo_alpha_opt.png/pdf
- fig2_cbo_multi_param.png/pdf
- fig3_rate_curves.png/pdf
- fig4_alpha_comparison.png/pdf
- fig5_entropy_bo_advantage.png/pdf
- cbo_diqkd_corrected_report.pdf

Important: finite_key_proxy is not an EAT-certified finite-key function. Replace it with EAT_KeyLength before claiming finite-key certified security.
"""
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    print(json.dumps(best, indent=2))
    print("Report:", os.path.abspath(report))


if __name__ == "__main__":
    main()
