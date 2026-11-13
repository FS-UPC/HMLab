"""
uncertainty.py — parameter uncertainty and statistical model selection.

New in HMLab v1.1.  Everything here works on the **mass basis** (mg/L, mg/g),
the basis every model is fitted on; the helpers at the end reproject standard
errors and bootstrap distributions onto the molar and charge bases.

Provided quantities
-------------------
* Standard error (SE) of every fitted parameter, from the covariance matrix
  returned by the nonlinear least-squares fit (``scipy.optimize.curve_fit``,
  covariance scaled by the residual variance).
* Information criteria for least-squares fits with Gaussian errors::

      AIC  = n·ln(RSS/n) + 2K
      AICc = AIC + 2K(K+1)/(n−K−1)          (Hurvich & Tsai, 1989)
      BIC  = n·ln(RSS/n) + K·ln(n)          (Schwarz, 1978)

  with K = p + 1 (the p model parameters plus the error variance).  The
  additive constant n·(1 + ln 2π) is omitted: it is the same for every model
  fitted to the same data, so it cancels in ΔAICc, ΔBIC and in the Akaike
  weights.  Only models fitted to the *same* n points are comparable.
* Bootstrap confidence intervals: at every experimental point the replicates
  are resampled with replacement, the model is refitted to the resampled
  means, and the percentile interval of the refitted parameters is reported.
  The random generator is seeded from a fixed seed and the series/model name,
  so every run reproduces the same intervals.
* Propagation of the bootstrap distributions to ratios between series (e.g.
  q_e of Cu over q_e of Pb on the molar basis, or q_e in a mixture over the
  mono-element value), with a percentile interval and P(ratio > 1).

The module is free of Streamlit imports so it can be unit-tested and reused
outside the UI (see ``validation/``).
"""

from __future__ import annotations

import warnings
import zlib

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

# ── Defaults (the values quoted in the article) ───────────────────────────────

DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 42
DEFAULT_CI_LEVEL = 95.0

_TINY = 1e-300


# ══════════════════════════════════════════════════════════════════════════════
# Goodness of fit and information criteria
# ══════════════════════════════════════════════════════════════════════════════

def information_criteria(rss: float, n: int, n_params: int) -> dict:
    """
    AIC, AICc and BIC of a least-squares fit with *n_params* fitted
    parameters to *n* points.  Values that cannot be defined (too few points)
    are NaN.
    """
    nan = float("nan")
    out = {"n": int(n), "k": int(n_params), "AIC": nan, "AICc": nan, "BIC": nan}
    if n is None or n <= 0 or rss is None or not np.isfinite(rss):
        return out
    K = n_params + 1                         # + error variance
    loglik_term = n * np.log(max(float(rss), _TINY) / n)
    aic = loglik_term + 2.0 * K
    out["AIC"] = float(aic)
    if n - K - 1 > 0:
        out["AICc"] = float(aic + 2.0 * K * (K + 1) / (n - K - 1))
    out["BIC"] = float(loglik_term + K * np.log(n))
    return out


def goodness_of_fit(y, y_pred, n_params: int) -> dict:
    """R², MAE, RSS, AIC, AICc and BIC of a prediction *y_pred* of *y*."""
    y = np.asarray(y, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y - y_pred
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - y.mean()) ** 2)) if len(y) else float("nan")
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    out = {
        "r2":  float(r2),
        "mae": float(np.mean(np.abs(resid))) if len(y) else float("nan"),
        "rss": rss,
    }
    out.update(information_criteria(rss, len(y), n_params))
    return out


def fit_model(model_fn, x, y, p0, bounds=(-np.inf, np.inf),
              maxfev: int = 20_000) -> dict | None:
    """
    Bounded nonlinear least-squares fit with uncertainty and model-selection
    statistics.

    Returns ``{"popt", "pcov", "se", "r2", "mae", "rss", "n", "k", "AIC",
    "AICc", "BIC"}`` (arrays as numpy arrays) or None when the fit fails.
    ``se`` is NaN for parameters whose variance cannot be estimated (e.g. as
    many points as parameters).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < len(p0):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            popt, pcov = curve_fit(model_fn, x, y, p0=p0, bounds=bounds,
                                   maxfev=maxfev)
        y_pred = model_fn(x, *popt)
        if not np.all(np.isfinite(y_pred)):
            return None
    except Exception:
        return None
    pcov = np.asarray(pcov, dtype=float)
    diag = np.diag(pcov) if pcov.ndim == 2 else np.full(len(popt), np.nan)
    se = np.where(np.isfinite(diag) & (diag >= 0), np.sqrt(np.abs(diag)), np.nan)
    out = {"popt": np.asarray(popt, dtype=float), "pcov": pcov, "se": se}
    out.update(goodness_of_fit(y, y_pred, len(popt)))
    return out


def linear_fit(x, y) -> dict:
    """
    Ordinary least squares y = a·x + b with the same statistics as
    :func:`fit_model`; parameters returned as ``popt = [a, b]``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ coef
    stats = goodness_of_fit(y, y_pred, 2)
    n = len(x)
    if n > 2:
        s2 = stats["rss"] / (n - 2)
        try:
            pcov = s2 * np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            pcov = np.full((2, 2), np.nan)
    else:
        pcov = np.full((2, 2), np.nan)
    se = np.sqrt(np.abs(np.diag(pcov)))
    return {"popt": coef, "pcov": pcov, "se": se, **stats}


# ══════════════════════════════════════════════════════════════════════════════
# Model selection
# ══════════════════════════════════════════════════════════════════════════════

def rank_models(rows: list[dict]) -> list[dict]:
    """
    Add ΔAICc, Akaike weight w and ΔBIC to every row of a per-series
    model-comparison table.

    Each row needs ``n``, ``AICc`` and ``BIC``.  Models are only comparable
    when they were fitted to the same points, so the comparison set is the
    group of rows sharing the most common (largest) n; rows fitted to fewer
    points (e.g. Halsey, restricted to Cₑ < 1 mg/L) get NaN and a note.
    """
    if not rows:
        return rows
    ns = [r.get("n") for r in rows if r.get("n")]
    if not ns:
        return rows
    n_ref = max(ns)
    comp = [r for r in rows
            if r.get("n") == n_ref and np.isfinite(r.get("AICc", np.nan))]
    comp_bic = [r for r in rows
                if r.get("n") == n_ref and np.isfinite(r.get("BIC", np.nan))]
    best_aicc = min((r["AICc"] for r in comp), default=np.nan)
    best_bic = min((r["BIC"] for r in comp_bic), default=np.nan)
    wsum = sum(np.exp(-0.5 * (r["AICc"] - best_aicc)) for r in comp) if comp else 0

    for r in rows:
        if r.get("n") != n_ref:
            r["ΔAICc"] = r["w (AICc)"] = r["ΔBIC"] = float("nan")
            r["Note"] = f"fitted to {r.get('n')} of {n_ref} points — not comparable"
            continue
        if np.isfinite(r.get("AICc", np.nan)) and wsum > 0:
            r["ΔAICc"] = float(r["AICc"] - best_aicc)
            r["w (AICc)"] = float(np.exp(-0.5 * r["ΔAICc"]) / wsum)
        else:
            r["ΔAICc"] = r["w (AICc)"] = float("nan")
            r.setdefault("Note", "too few points for AICc")
        r["ΔBIC"] = (float(r["BIC"] - best_bic)
                     if np.isfinite(r.get("BIC", np.nan)) else float("nan"))
        r.setdefault("Note", "")
    return rows


def best_models(rows: list[dict]) -> tuple[str | None, str | None]:
    """Names of the models with ΔAICc = 0 and ΔBIC = 0 in a ranked table."""
    def pick(col):
        cand = [r for r in rows if np.isfinite(r.get(col, np.nan))]
        return min(cand, key=lambda r: r[col])["Model"] if cand else None
    return pick("ΔAICc"), pick("ΔBIC")


# ══════════════════════════════════════════════════════════════════════════════
# Bootstrap of the replicates
# ══════════════════════════════════════════════════════════════════════════════

def replicate_groups(x_reps: list, y_reps: list) -> list[np.ndarray]:
    """
    Pack the replicates of every experimental point into ``(r_i, 2)`` arrays
    of ``[x, y]`` pairs, in the order of the points used in the fit.

    For kinetics x is the contact time (identical for every replicate); for
    isotherms x is Cₑ and y is qₑ of the same replicate, so a resampled
    replicate keeps its own (Cₑ, qₑ) pair.
    """
    groups = []
    for xs, ys in zip(x_reps, y_reps):
        xs = np.atleast_1d(np.asarray(xs, dtype=float))
        ys = np.atleast_1d(np.asarray(ys, dtype=float))
        if xs.size == 1 and ys.size > 1:
            xs = np.full(ys.size, xs.item())
        groups.append(np.column_stack([xs, ys]))
    return groups


def has_replicates(groups: list[np.ndarray]) -> bool:
    """True when at least one point has two or more replicates."""
    return any(len(g) >= 2 for g in groups)


def series_seed(seed: int, key: str) -> np.random.Generator:
    """A reproducible generator for one (series, model) pair."""
    return np.random.default_rng([int(seed), zlib.crc32(key.encode("utf-8"))])


def bootstrap_fit(model_fn, groups: list[np.ndarray], popt, bounds,
                  n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                  key: str = "", maxfev: int = 5_000) -> dict | None:
    """
    Nonparametric bootstrap of the replicates.

    For each of *n_boot* resamples, the replicates of every point are drawn
    with replacement (independently at each point, keeping the number of
    replicates), the resampled means are computed and the model is refitted
    to them, starting from the point estimate *popt*.

    Returns ``{"boot": (n_ok, p) array, "n_ok": int, "n_fail": int}`` or
    None when no point has replicates.
    """
    if not groups or not has_replicates(groups):
        return None
    rng = series_seed(seed, key)
    n_pts = len(groups)
    xb = np.empty((n_boot, n_pts))
    yb = np.empty((n_boot, n_pts))
    for i, g in enumerate(groups):
        r = len(g)
        if r == 1:
            xb[:, i] = g[0, 0]
            yb[:, i] = g[0, 1]
            continue
        idx = rng.integers(0, r, size=(n_boot, r))
        res = g[idx]                       # (n_boot, r, 2)
        xb[:, i] = res[:, :, 0].mean(axis=1)
        yb[:, i] = res[:, :, 1].mean(axis=1)

    p0 = np.asarray(popt, dtype=float)
    lo, hi = bounds
    lo = np.broadcast_to(np.asarray(lo, dtype=float), p0.shape)
    hi = np.broadcast_to(np.asarray(hi, dtype=float), p0.shape)
    p0 = np.clip(p0, lo + 1e-12 * (np.abs(lo) + 1), hi)

    # Speed: each resample is first refitted with the unconstrained
    # Levenberg–Marquardt solver (≈10× faster than the bounded TRF solver);
    # when that optimum lies inside the bounds it is also the bounded
    # optimum, otherwise the resample is refitted with the bounds enforced.
    boot, n_fail = [], 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in range(n_boot):
            p = None
            try:
                p_lm, _ = curve_fit(model_fn, xb[b], yb[b], p0=p0,
                                    method="lm", maxfev=maxfev)
                if np.all(np.isfinite(p_lm)) and np.all(p_lm >= lo) \
                        and np.all(p_lm <= hi):
                    p = p_lm
            except Exception:
                p = None
            if p is None:
                try:
                    p, _ = curve_fit(model_fn, xb[b], yb[b], p0=p0,
                                     bounds=bounds, maxfev=maxfev)
                except Exception:
                    p = None
            if p is not None and np.all(np.isfinite(p)):
                boot.append(p)
            else:
                n_fail += 1
    if not boot:
        return None
    return {"boot": np.asarray(boot), "n_ok": len(boot), "n_fail": n_fail}


def percentile_ci(samples, level: float = DEFAULT_CI_LEVEL):
    """(low, high) percentile interval of *samples* along axis 0."""
    a = (100.0 - level) / 2.0
    s = np.asarray(samples, dtype=float)
    if s.size == 0:
        return None
    lo, hi = np.nanpercentile(s, [a, 100.0 - a], axis=0)
    return lo, hi


# ══════════════════════════════════════════════════════════════════════════════
# Basis reprojection of SEs and bootstrap distributions
# ══════════════════════════════════════════════════════════════════════════════
#
# Default models fitted on the mass basis and their reprojection to a basis
# whose capacity factor is f (q_new = f·q_mass, C_new = f·C_mass):
#
#   PFO         (qe, k1)    → (f·qe, k1)
#   PSO         (qe, k2)    → (f·qe, k2/f)
#   Langmuir    (qmax, KL)  → (f·qmax, KL/f)
#   Freundlich  (KF, n)     → (KF·f^(1−1/n), n)

PARAM_NAMES = {
    "PFO":        ("qe", "k1"),
    "PSO":        ("qe", "k2"),
    "Langmuir":   ("qmax", "KL"),
    "Freundlich": ("KF", "n"),
}


def reproject(model: str, params, f: float) -> np.ndarray:
    """
    Reproject default-model parameters (one vector, or an array of bootstrap
    rows) from the mass basis to a basis with factor *f*.
    """
    p = np.array(params, dtype=float, copy=True)
    if f == 1.0:
        return p
    a, b = p[..., 0], p[..., 1]
    if model == "PFO":
        p[..., 0] = a * f
    elif model == "PSO":
        p[..., 0] = a * f
        p[..., 1] = b / f
    elif model == "Langmuir":
        p[..., 0] = a * f
        p[..., 1] = b / f
    elif model == "Freundlich":
        p[..., 0] = a * f ** (1.0 - 1.0 / b)
    return p


def transform_se(transform, popt, pcov) -> np.ndarray:
    """
    Delta-method SE of ``transform(popt)``: J·Σ·Jᵀ with a numerical Jacobian.
    Exact for the linear rescalings above; first-order for K_F (which mixes
    K_F and n).
    """
    p = np.asarray(popt, dtype=float)
    cov = np.asarray(pcov, dtype=float)
    if cov.shape != (len(p), len(p)) or not np.all(np.isfinite(cov)):
        return np.full(len(np.atleast_1d(transform(p))), np.nan)
    g0 = np.atleast_1d(np.asarray(transform(p), dtype=float))
    J = np.zeros((len(g0), len(p)))
    for j in range(len(p)):
        h = 1e-6 * max(abs(p[j]), 1e-12)
        dp = p.copy()
        dp[j] += h
        J[:, j] = (np.atleast_1d(np.asarray(transform(dp), dtype=float)) - g0) / h
    var = np.einsum("ij,jk,ik->i", J, cov, J)
    return np.sqrt(np.abs(var))


def reproject_se(model: str, popt, pcov, f: float) -> np.ndarray:
    """SE of the default-model parameters on a basis with factor *f*."""
    if f == 1.0:
        cov = np.asarray(pcov, dtype=float)
        return np.sqrt(np.abs(np.diag(cov))) if cov.ndim == 2 else np.nan
    return transform_se(lambda q: reproject(model, q, f), popt, pcov)


# ══════════════════════════════════════════════════════════════════════════════
# Ratios between series
# ══════════════════════════════════════════════════════════════════════════════

def ratio_stats(num_boot, den_boot, num_point: float, den_point: float,
                level: float = DEFAULT_CI_LEVEL) -> dict:
    """
    Point estimate, percentile interval and P(ratio > 1) of num/den, from two
    independent bootstrap distributions (paired by resample index).
    """
    out = {"ratio": float("nan"), "ci_low": float("nan"),
           "ci_high": float("nan"), "p_gt_1": float("nan"), "n": 0}
    if den_point and np.isfinite(den_point):
        out["ratio"] = float(num_point / den_point)
    if num_boot is None or den_boot is None:
        return out
    a = np.asarray(num_boot, dtype=float)
    b = np.asarray(den_boot, dtype=float)
    m = min(len(a), len(b))
    if m == 0:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a[:m] / b[:m]
    r = r[np.isfinite(r)]
    if r.size == 0:
        return out
    lo, hi = percentile_ci(r, level)
    out.update({"ci_low": float(lo), "ci_high": float(hi),
                "p_gt_1": float(np.mean(r > 1.0)), "n": int(r.size)})
    return out


def comparable_pairs(series: list[dict]) -> list[tuple[int, int, str]]:
    """
    Pairs of series whose parameter ratio is meaningful, as
    ``(i_num, i_den, kind)``:

    * ``between metals (mono)`` — two mono-element series of different metals;
    * ``within mixture``        — two metals of the same multi-element matrix;
    * ``mixture / mono``        — one metal in a mixture over its own
                                  mono-element reference (the Level-2 R_q).

    Series are matched on adsorbent, dose and pH; each unordered pair of
    different metals appears once, with the alphabetically first metal in
    the numerator.
    """
    pairs = []
    for i, a in enumerate(series):
        for j, b in enumerate(series):
            if i == j:
                continue
            same_cond = (a.get("ads") == b.get("ads")
                         and a.get("adsconc") == b.get("adsconc")
                         and a.get("pH") == b.get("pH"))
            if not same_cond:
                continue
            ma, mb = a["metal"], b["metal"]
            if ma == mb:
                if a["solution"] != "Mono" and b["solution"] == "Mono":
                    pairs.append((i, j, "mixture / mono"))
                continue
            if ma > mb:
                continue
            if a["solution"] == "Mono" and b["solution"] == "Mono":
                if a.get("N") is not None and b.get("N") is not None \
                        and a.get("N") != b.get("N"):
                    continue
                pairs.append((i, j, "between metals (mono)"))
            elif a["solution"] != "Mono" and a["system"] == b["system"]:
                pairs.append((i, j, "within mixture"))
    return pairs
