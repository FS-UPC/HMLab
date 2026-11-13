"""
uncertainty_ui.py — Streamlit glue for the uncertainty engine (HMLab v1.1).

Keeps the Kinetics and Isotherms tabs short: reads the sidebar settings,
caches the bootstrap (2000 refits per model and series would otherwise be
repeated on every Streamlit rerun) and formats "value ± SE [CI]" strings.
The numerical work itself lives in :mod:`uncertainty`.
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from uncertainty import (
    DEFAULT_CI_LEVEL,
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    bootstrap_fit,
    percentile_ci,
    reproject,
    reproject_se,
)
from utils import freundlich, langmuir, model_first_order, model_second_order

# Default models: function and bounds (identical to the point fits).
MODEL_SPECS = {
    "PFO":        (model_first_order,  ([0.0, 0.0],  [np.inf, np.inf])),
    "PSO":        (model_second_order, ([0.0, 0.0],  [np.inf, np.inf])),
    "Langmuir":   (langmuir,           ([0.0, 0.0],  [np.inf, np.inf])),
    "Freundlich": (freundlich,         ([0.0, 1e-6], [np.inf, np.inf])),
}


def settings() -> dict:
    """Uncertainty settings chosen in the sidebar (defaults if absent)."""
    return st.session_state.get("unc_settings", {
        "bootstrap": True, "n_boot": DEFAULT_N_BOOT,
        "seed": DEFAULT_SEED, "level": DEFAULT_CI_LEVEL,
    })


@st.cache_data(show_spinner=False, max_entries=1024)
def _cached_bootstrap(model: str, groups: tuple, popt: tuple,
                      n_boot: int, seed: int, key: str):
    fn, bounds = MODEL_SPECS[model]
    arrs = [np.asarray(g, dtype=float) for g in groups]
    return bootstrap_fit(fn, arrs, popt, bounds, n_boot=n_boot, seed=seed,
                         key=key)


def run_bootstrap(model: str, groups: list, popt, key: str) -> dict | None:
    """Cached bootstrap of one default model, honouring the sidebar settings."""
    cfg = settings()
    if not cfg.get("bootstrap", True) or popt is None:
        return None
    if not any(len(g) >= 2 for g in groups):
        return None
    g_tuple = tuple(tuple(map(tuple, np.asarray(g, dtype=float))) for g in groups)
    return _cached_bootstrap(model, g_tuple, tuple(float(v) for v in popt),
                             int(cfg["n_boot"]), int(cfg["seed"]), key)


def display_uncertainty(model: str, fit: dict, f: float) -> dict:
    """
    SEs and CIs of a default model on the display basis (factor *f*).

    Returns ``{"se": array, "ci": (lo, hi) arrays or None}``.
    """
    out = {"se": None, "ci": None}
    if fit is None:
        return out
    out["se"] = reproject_se(model, fit["popt"], fit["pcov"], f)
    boot = fit.get("boot")
    if boot is not None and len(boot):
        out["ci"] = percentile_ci(reproject(model, boot, f),
                                  settings().get("level", DEFAULT_CI_LEVEL))
    return out


def fmt(value, se=None, ci=None, digits: int = 5, unit: str = "") -> str:
    """'**12.30619** ± 0.37776 mg/g  (95% CI 11.687 – 12.941)'."""
    def num(v):
        if v is None or not np.isfinite(v):
            return "n/a"
        return f"{v:.{digits}g}" if abs(v) >= 1e5 or abs(v) < 1e-3 and v != 0 \
            else f"{v:.{digits}f}"
    s = f"**{num(value)}**"
    if se is not None and np.isfinite(se):
        s += f" ± {num(se)}"
    if unit:
        s += f" {unit}"
    if ci is not None and all(np.isfinite(c) for c in ci):
        lvl = settings().get("level", DEFAULT_CI_LEVEL)
        s += f"  ({lvl:g}% CI {num(ci[0])} – {num(ci[1])})"
    return s


def ic_line(fit: dict) -> str:
    """'AICc = 9.36 · BIC = 8.39 · n = 13' for a fit-statistics dict."""
    if not fit:
        return ""
    def v(x):
        return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f}"
    return (f"AIC = **{v(fit.get('AIC'))}** · AICc = **{v(fit.get('AICc'))}** · "
            f"BIC = **{v(fit.get('BIC'))}**  (n = {fit.get('n')}, "
            f"p = {fit.get('k')})")
