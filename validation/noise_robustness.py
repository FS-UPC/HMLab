#!/usr/bin/env python3
"""
validation/noise_robustness.py — Monte Carlo robustness of the competitiveness
analysis to measurement noise (HMLab v1.1, reply to Reviewer #4, comment 4.3).

The Pb/Cu/Cr benchmark of the article has one replicate per point and only
1–2 % noise, so on its own it cannot show whether the competitiveness
conclusions survive realistic experimental scatter.  This script

1. reads the 14 Mode 2 workbooks of the benchmark (``hmlabfiles/Ads PbCuCr
   Modo2.zip``) with HMLab's own reader;
2. fits every series with HMLab's engines and takes the fitted PSO (kinetics)
   and Langmuir (isotherms) curves as the noise-free reference, keeping the
   experimental design (contact times, initial concentrations, dose);
3. adds multiplicative Gaussian noise, C' = C·(1 + CV·ε), to every measured
   concentration (Cₜ, Cₑ), for CV = 1, 2, 5 and 10 % (the distributed
   benchmark carries ≈0.1–0.5 % on Cₜ and ≈1–2 % on Cₑ; 5–10 % is the
   replicate scatter of the hybrid Cu/Pb dataset), N = 500 realisations per
   level with a fixed seed;
4. runs the complete HMLab chain on every realisation — PFO/PSO and Langmuir
   fits on the mass basis, the same records the Kinetics and Isotherms tabs
   build, Level 1–3 indicators and the kinetic × isotherm cross-axis
   classification — and records how often each noise-free conclusion is
   reproduced.

HMLab itself is not modified: the script imports its modules.  Results are
written to ``validation/results/``.

Usage (from the repository root)::

    python validation/noise_robustness.py            # N = 500, seed 2026
    python validation/noise_robustness.py --n 100    # quicker run
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import logging  # noqa: E402
logging.getLogger("streamlit").setLevel(logging.ERROR)

from indicators import (  # noqa: E402
    KIN_REF_FIT,
    apply_kinetic_reference,
    cross_axis,
    level1,
    level2,
    level3_pairwise,
    level3_reciprocity,
    solution_type,
)
from mode2 import read_mode2_file  # noqa: E402
from tabs.isotherms import _build_records as build_iso_records  # noqa: E402
from tabs.kinetics import _build_records as build_kin_records  # noqa: E402
from uncertainty import fit_model  # noqa: E402
from units import MASS_BASIS, MOLAR_BASIS, CHARGE_BASIS  # noqa: E402
from utils import (  # noqa: E402
    langmuir,
    model_first_order,
    model_second_order,
)

BENCHMARK_ZIP = os.path.join(ROOT, "hmlabfiles", "Ads PbCuCr Modo2.zip")
OUT_DIR = os.path.join(ROOT, "validation", "results")
NOISE_LEVELS = (0.01, 0.02, 0.05, 0.10)
BOUNDS = ([0.0, 0.0], [np.inf, np.inf])


# ══════════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════════

def load_benchmark(path: str = BENCHMARK_ZIP) -> list[dict]:
    """One entry per (workbook, metal): the series of the benchmark."""
    series = []
    with zipfile.ZipFile(path) as zf:
        for name in sorted(zf.namelist()):
            base = os.path.basename(name)
            if not base.lower().endswith(".xlsx"):
                continue
            data = read_mode2_file(io.BytesIO(zf.read(name)), base)
            meta = data["meta"]
            pts = pd.DataFrame(data["points"])
            system = "+".join(m["code"] for m in meta["metals"])
            for metal, g in pts.groupby("metal", sort=False):
                g = g.sort_values("x")
                series.append({
                    "study": meta["type"],
                    "Metal": metal, "System": system,
                    "Solution": solution_type(meta["n_metals"]),
                    "AdsCode": meta["AdsCode"], "AdsConc": meta["AdsConc"],
                    "pH": meta.get("pH"),
                    "x": g["x"].to_numpy(float),
                    "C0": g["C0"].to_numpy(float),
                    "C": g["C"].to_numpy(float),
                })
    return series


# ══════════════════════════════════════════════════════════════════════════════
# HMLab chain (same fits, records and indicators as the app)
# ══════════════════════════════════════════════════════════════════════════════

def _fit_kinetic_series(s: dict) -> dict:
    t, q = s["x"], (s["C0"] - s["C"]) / s["AdsConc"]
    guess = max(q.max() * 1.1, 1e-6)
    f1 = fit_model(model_first_order, t, q, [guess, 0.01], BOUNDS)
    f2 = fit_model(model_second_order, t, q, [guess, 0.001], BOUNDS)
    label = f"{s['Metal']} [{s['System']}] ({s['Solution']})"
    res = {"Metal": s["Metal"], "System": s["System"],
           "Solution": s["Solution"], "label": label,
           "AdsCode": s["AdsCode"], "AdsConc": s["AdsConc"],
           "q_last_mg": float(q[-1]), "Ct_last_mg": float(s["C"][-1]),
           "t_last": float(t[-1])}
    if f1:
        res["1st"] = {"qe_mg": float(f1["popt"][0]), "k1": float(f1["popt"][1]),
                      "r2": f1["r2"]}
    if f2:
        res["2nd"] = {"qe_mg": float(f2["popt"][0]), "k2_mg": float(f2["popt"][1]),
                      "r2": f2["r2"]}
    return res


def _fit_isotherm_series(s: dict) -> dict:
    Ce, qe = s["C"], (s["C0"] - s["C"]) / s["AdsConc"]
    order = np.argsort(Ce)
    Ce, qe, C0 = Ce[order], qe[order], s["C0"][order]
    m = (Ce > 0) & (qe > 0)
    Ce_m, qe_m = Ce[m], qe[m]
    guess = max(qe_m.max() * 1.2, 1e-6) if len(qe_m) else 25.0
    fL = fit_model(langmuir, Ce_m, qe_m, [guess, 1.0], BOUNDS)
    res = {"Metal": s["Metal"], "System": s["System"],
           "Solution": s["Solution"],
           "label": f"{s['Metal']} [{s['System']}] ({s['Solution']})",
           "Ads": s["AdsCode"], "Cads": s["AdsConc"], "Ce_mg": Ce_m}
    if fL:
        qmax, KL = map(float, fL["popt"])
        res["langmuir"] = {"qmax_mg": qmax, "KL_mg": KL,
                           "RL": 1.0 / (1.0 + KL * float(C0.max()))}
    return res


def analyse(series: list[dict]) -> dict:
    """Fits + records + indicators of one dataset realisation."""
    kin = [_fit_kinetic_series(s) for s in series if s["study"] == "kinetics"]
    iso = [_fit_isotherm_series(s) for s in series if s["study"] == "isotherm"]
    k_rec = apply_kinetic_reference(
        [r for r in build_kin_records(kin) if r.get("qe_mg") is not None],
        KIN_REF_FIT)
    i_rec = [r for r in build_iso_records(iso) if r.get("qe_mg") is not None]

    def split(recs):
        return ([r for r in recs if r["solution"] != "Mono"],
                [r for r in recs if r["solution"] == "Mono"])

    k_mix, k_mono = split(k_rec)
    i_mix, i_mono = split(i_rec)
    k_l2, i_l2 = level2(k_mix, k_mono), level2(i_mix, i_mono)
    tern = next(r["system"] for r in k_rec if r["solution"] == "Tri")
    return {
        "kin_records": k_rec, "iso_records": i_rec,
        "kin_l1_tri": level1([r for r in k_rec if r["system"] == tern]),
        "iso_l1_tri": level1([r for r in i_rec if r["system"] == tern]),
        "kin_l2": k_l2, "iso_l2": i_l2,
        "reciprocity": level3_reciprocity(level3_pairwise(k_rec)),
        "cross": cross_axis(k_l2, i_l2),
        "ternary": tern,
    }


def conclusions(res: dict) -> dict:
    """The qualitative conclusions the article draws from the benchmark."""
    out = {}
    for study, recs, key in (("kinetics", res["kin_records"], "qe_mg"),
                             ("isotherms", res["iso_records"], "qe_mg")):
        mono = sorted((r for r in recs if r["solution"] == "Mono"),
                      key=lambda r: -r[key])
        out[f"affinity order ({study}, mono q)"] = " > ".join(r["metal"] for r in mono)
    for study, l1 in (("kinetics", res["kin_l1_tri"]), ("isotherms", res["iso_l1_tri"])):
        for basis, col in (("mass", "f_mass"), ("molar", "f_mol"), ("charge", "f_charge")):
            out[f"Level-1 leader, ternary ({study}, {basis})"] = \
                l1.loc[l1[col].idxmax(), "Metal"]
    for _, r in res["reciprocity"].iterrows():
        out[f"Level-3 dominance {r['Pair']}"] = r["Dominance"]
    for _, r in res["cross"].iterrows():
        out[f"class {r['Metal']} in {r['System']}"] = r["Interpretation"].split(":")[0]
    return out


# Groups of conclusions reported jointly (all members must be reproduced).
GROUPS = {
    "Mono-element affinity order Pb > Cu > Cr (kinetics and isotherms)":
        lambda k: k.startswith("affinity order"),
    "Level-1 leader of the ternary, isotherm capacities (3 bases)":
        lambda k: k.startswith("Level-1") and "isotherms" in k,
    "Level-1 leader of the ternary, kinetic capacities (3 bases)":
        lambda k: k.startswith("Level-1") and "kinetics" in k,
    "Level-3 pair dominance (3 binary pairs, kinetics)":
        lambda k: k.startswith("Level-3"),
    "Cross-axis competition class (9 metal-mixture cases)":
        lambda k: k.startswith("class"),
}


def indicator_values(res: dict) -> dict:
    """Numerical indicators whose distribution is reported (ternary mixture)."""
    vals = {}
    tern = res["ternary"]
    for study, l2 in (("kin", res["kin_l2"]), ("iso", res["iso_l2"])):
        for _, r in l2[l2["System"] == tern].iterrows():
            vals[f"S_q {study} {r['Metal']}"] = r.get("S_q = 1 − R_q")
    for _, r in res["cross"][res["cross"]["System"] == tern].iterrows():
        vals[f"R_v {r['Metal']}"] = r["R_v (kinetics)"]
        vals[f"R_K {r['Metal']}"] = r["R_K (affinity)"]
    return vals


# ══════════════════════════════════════════════════════════════════════════════
# Noise-free reference and noisy realisations
# ══════════════════════════════════════════════════════════════════════════════

def noise_free(series: list[dict]) -> list[dict]:
    """Replace every measured concentration by the fitted-model value."""
    clean = []
    for s in series:
        s2 = dict(s)
        dose = s["AdsConc"]
        if s["study"] == "kinetics":
            fit = _fit_kinetic_series(s)["2nd"]
            q = model_second_order(s["x"], fit["qe_mg"], fit["k2_mg"])
            s2["C"] = s["C0"] - dose * q
        else:
            L = _fit_isotherm_series(s)["langmuir"]
            qm, K, C0 = L["qmax_mg"], L["KL_mg"], s["C0"]
            # mass balance C0 = Ce + dose·qm·K·Ce/(1 + K·Ce)  →  quadratic in Ce
            b = 1.0 + dose * qm * K - K * C0
            s2["C"] = (-b + np.sqrt(b * b + 4.0 * K * C0)) / (2.0 * K)
        clean.append(s2)
    return clean


def add_noise(series: list[dict], cv: float, rng) -> list[dict]:
    noisy = []
    for s in series:
        s2 = dict(s)
        s2["C"] = np.maximum(s["C"] * (1.0 + cv * rng.standard_normal(len(s["C"]))),
                             0.0)
        noisy.append(s2)
    return noisy


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=500, help="realisations per level")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    data = load_benchmark()
    ref_measured = conclusions(analyse(data))
    clean = noise_free(data)
    ref = conclusions(analyse(clean))
    changed = {k: (ref_measured.get(k), v) for k, v in ref.items()
               if ref_measured.get(k) != v}

    rows, dist = [], []
    for cv in NOISE_LEVELS:
        rng = np.random.default_rng([args.seed, int(round(cv * 1000))])
        hits = {k: 0 for k in ref}
        g_hits = {g: 0 for g in GROUPS}
        all_hits = 0
        vals = []
        for _ in range(args.n):
            res = analyse(add_noise(clean, cv, rng))
            c = conclusions(res)
            ok_all = True
            for k, v in ref.items():
                if c.get(k) == v:
                    hits[k] += 1
                else:
                    ok_all = False
            all_hits += ok_all
            for g, member in GROUPS.items():
                g_hits[g] += all(c.get(k) == v for k, v in ref.items() if member(k))
            vals.append(indicator_values(res))
        for k, v in ref.items():
            rows.append({"CV (%)": cv * 100, "Conclusion": k,
                         "Noise-free value": v,
                         "Recovered (%)": 100.0 * hits[k] / args.n})
        for g in GROUPS:
            rows.append({"CV (%)": cv * 100, "Conclusion": "GROUP: " + g,
                         "Noise-free value": "(all members)",
                         "Recovered (%)": 100.0 * g_hits[g] / args.n})
        rows.append({"CV (%)": cv * 100, "Conclusion": "ALL conclusions jointly",
                     "Noise-free value": "", "Recovered (%)": 100.0 * all_hits / args.n})
        vdf = pd.DataFrame(vals)
        ref_vals = indicator_values(analyse(clean))
        for col in vdf.columns:
            x = vdf[col].astype(float).dropna()
            dist.append({"CV (%)": cv * 100, "Indicator": col,
                         "Noise-free": ref_vals.get(col),
                         "Median": x.median(),
                         "p2.5": x.quantile(0.025), "p97.5": x.quantile(0.975)})

    summary = pd.DataFrame(rows)
    pivot = summary.pivot_table(index="Conclusion", columns="CV (%)",
                                values="Recovered (%)", sort=False)
    distdf = pd.DataFrame(dist)
    summary.to_csv(os.path.join(args.out, "noise_robustness_conclusions.csv"), index=False)
    distdf.to_csv(os.path.join(args.out, "noise_robustness_indicators.csv"), index=False)

    lines = [
        "HMLab v1.1 — Monte Carlo robustness of the Pb/Cu/Cr competitiveness analysis",
        f"N = {args.n} realisations per noise level, seed = {args.seed}; "
        "multiplicative Gaussian noise on every measured Cₜ and Cₑ.",
        "Noise-free reference = HMLab PSO / Langmuir fits of the benchmark.",
        "",
        "Noise-free conclusions:",
    ] + [f"  {k}: {v}" for k, v in ref.items()]
    if changed:
        lines += ["", "Conclusions that differ between the distributed (1–2 % noise) "
                  "benchmark and its noise-free reference:"]
        lines += [f"  {k}: benchmark = {a}, noise-free = {b}" for k, (a, b) in changed.items()]
    lines += ["", "Percentage of realisations reproducing each conclusion:",
              pivot.round(1).to_string(), "",
              "Indicators of the ternary mixture — median [p2.5, p97.5]:",
              distdf.round(3).to_string(index=False)]
    txt = "\n".join(lines)
    with open(os.path.join(args.out, "noise_robustness_summary.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
