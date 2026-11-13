#!/usr/bin/env python3
"""
figures/make_article_figures.py — regenerate the data figures of the HMLab
SoftwareX article from the example datasets in ``hmlabfiles/``.

Every number plotted comes from HMLab's own engines: the Mode 2 reader
(``mode2.py``), the fits (``uncertainty.fit_model`` with the models of
``utils.py``), the basis conversion (``units.py``) and the competitiveness
indicators (``indicators.py``), through the same records the Kinetics and
Isotherms tabs build (the pipeline of ``validation/noise_robustness.py``,
which is checked to give the same indicator tables as the app).

    Fig. 1  fig_kinetics_expPbCu.pdf         hybrid Cu/Pb kinetics, mass and molar
    Fig. 2  fig_isotherms_expPbCu.pdf        hybrid Cu/Pb isotherms, mass and molar
    Fig. 4  fig_indicators_pbcucr.pdf        Level-1 fractions (isotherm) and S_q
    Fig. 5  fig_competitiveness_pbcucr.pdf   Level-1 fractions (kinetic), cross-axis
    Fig. 6  fig_kinetics_pbcucr.pdf          benchmark kinetics, mono vs ternary
            fig_isotherms_pbcucr.pdf         benchmark isotherms, mono vs ternary

Fig. 3 (software architecture) is drawn by ``make_fig_architecture.py``.

Usage (from the repository root; needs matplotlib)::

    python figures/make_article_figures.py            # writes to figures/output/
    python figures/make_article_figures.py --out DIR
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "validation"))
warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from mode2 import read_mode2_file  # noqa: E402
from noise_robustness import analyse, load_benchmark  # noqa: E402
from uncertainty import fit_model  # noqa: E402
from units import MOLAR_BASIS, basis_factor  # noqa: E402
from utils import langmuir, model_second_order  # noqa: E402

HIB_DIR = os.path.join(ROOT, "hmlabfiles", "HIB_CuPb_hybrid_MODE2")
BOUNDS = ([0.0, 0.0], [np.inf, np.inf])

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

COL_EXP = {"Pb": "#E07B28", "Cu": "#2B7BBA"}
COL_SIM = {"Pb": "#2878D0", "Cu": "#F0652F", "Cr": "#23B07D"}
TAB = {"Pb": "tab:blue", "Cu": "tab:orange", "Cr": "tab:green"}
METALS = ("Pb", "Cu", "Cr")


# ══════════════════════════════════════════════════════════════════════════════
# Hybrid Cu/Pb dataset (Figs. 1–2)
# ══════════════════════════════════════════════════════════════════════════════

def hybrid_series(kind: str, metal: str) -> dict:
    """Per-point mean and between-replicate SD of q, the origin flag of R1,
    and the PSO (kinetics) or Langmuir (isotherm) fit, all on the mass basis."""
    name = f"S{kind}1{metal}M00HIB6p6.xlsx"
    path = os.path.join(HIB_DIR, name)
    data = read_mode2_file(path, name)
    pts = pd.DataFrame(data["points"])
    dose = data["meta"]["AdsConc"]
    pts["q"] = (pts["C0"] - pts["C"]) / dose
    origin = pd.read_excel(path, sheet_name="ORIGEM_DADOS")
    real_x = set(origin.loc[(origin["rep"] == 1)
                            & origin["origem"].str.startswith("REAL"),
                            origin.columns[1]])
    g = pts.groupby("x").agg(C=("C", "mean"), q=("q", "mean"),
                             q_sd=("q", "std")).reset_index()
    g["real"] = g["x"].isin(real_x)
    if kind == "K":
        x = g["x"].to_numpy(float)
        fit = fit_model(model_second_order, x, g["q"].to_numpy(float),
                        [g["q"].max() * 1.1, 0.001], BOUNDS)
    else:
        g = g.sort_values("C")
        x = g["C"].to_numpy(float)
        fit = fit_model(langmuir, x, g["q"].to_numpy(float),
                        [g["q"].max() * 1.2, 1.0], BOUNDS)
    return {"x": x, "q": g["q"].to_numpy(float), "sd": g["q_sd"].to_numpy(float),
            "real": g["real"].to_numpy(bool), "popt": fit["popt"]}


def fig_hybrid(kind: str, path: str) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, basis, title in ((axs[0], "mass", "(a) Mass basis"),
                             (axs[1], "mol", "(b) Molar basis")):
        for metal in ("Pb", "Cu"):
            d = hybrid_series(kind, metal)
            f = 1.0 if basis == "mass" else basis_factor(metal, MOLAR_BASIS)
            fx = 1.0 if (kind == "K" or basis == "mass") else f
            x, q, sd = d["x"] * fx, d["q"] * f, d["sd"] * f
            if kind == "K":
                xx = np.linspace(0, d["x"].max(), 400)
                yy = model_second_order(xx, *d["popt"])
            else:
                xx = np.linspace(0, d["x"].max() * 1.03, 400)
                yy = langmuir(xx, *d["popt"])
            c = COL_EXP[metal]
            ax.errorbar(x, q, yerr=sd, fmt="none", ecolor=c, capsize=2, lw=0.8)
            r = d["real"]
            ax.plot(x[r], q[r], "o", ms=4.5, color=c,
                    label=f"{metal}: 1 measured + 2 simulated replicates")
            if (~r).any():
                ax.plot(x[~r], q[~r], "o", ms=4.5, mfc="white", mec=c, mew=1.1,
                        label=f"{metal}: 3 simulated replicates")
            ax.plot(xx * fx, yy * f, "-", color=c, lw=1.2)
        unit_c = "mg L$^{-1}$" if basis == "mass" else "mmol L$^{-1}$"
        unit_q = "mg g$^{-1}$" if basis == "mass" else "mmol g$^{-1}$"
        ax.set_xlabel("$t$ (min)" if kind == "K" else f"$C_e$ ({unit_c})")
        ax.set_ylabel(("$q(t)$" if kind == "K" else "$q_e$") + f" ({unit_q})")
        ax.set_title(title, loc="left", fontsize=9)
    axs[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Simulated Pb/Cu/Cr benchmark (Figs. 4–6)
# ══════════════════════════════════════════════════════════════════════════════

def _bars(ax, l1: pd.DataFrame, colours: dict, width=0.26):
    cols = (("Mass", "f_mass"), ("Mol" if colours is COL_SIM else "Molar", "f_mol"),
            ("Charge", "f_charge"))
    xs = np.arange(len(cols))
    for k, metal in enumerate(METALS):
        row = l1[l1["Metal"] == metal].iloc[0]
        vals = [row[c] for _, c in cols]
        if colours is COL_SIM:
            vals = [100 * v for v in vals]
        ax.bar(xs + (k - 1) * width, vals, width, color=colours[metal],
               label=metal, edgecolor="white", linewidth=0.5)
    ax.set_xticks(xs, [lbl for lbl, _ in cols])
    ax.axhline(100 / 3 if colours is COL_SIM else 1 / 3, ls=":", lw=0.8,
               color="#555555")


def fig_indicators(res: dict, path: str) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    _bars(axs[0], res["iso_l1_tri"], COL_SIM)
    axs[0].set_ylabel("Adsorbed fraction (%)")
    axs[0].set_title("(a) Ternary mixture, by basis", loc="left", fontsize=9)
    axs[0].set_ylim(0, 60)
    axs[0].legend(ncol=3, frameon=False, fontsize=7.5, loc="upper center")
    tern = res["ternary"]
    kin = res["kin_l2"].set_index(["Metal", "System"])
    iso = res["iso_l2"].set_index(["Metal", "System"])
    xs = np.arange(len(METALS))
    sk = [100 * kin.loc[(m, tern), "S_q = 1 − R_q"] for m in METALS]
    si = [100 * iso.loc[(m, tern), "S_q = 1 − R_q"] for m in METALS]
    axs[1].bar(xs - 0.18, sk, 0.36, color="#4D4D4A",
               label="Kinetics ($q_e$, PSO)", edgecolor="white", linewidth=0.5)
    axs[1].bar(xs + 0.18, si, 0.36, color="#C5C5BA",
               label="Isotherm ($q_\\mathrm{max}$, Langmuir)",
               edgecolor="white", linewidth=0.5)
    axs[1].set_xticks(xs, METALS)
    axs[1].set_ylabel("Suppression $S_q$ (%)")
    axs[1].set_title("(b) Ternary vs. mono-element", loc="left", fontsize=9)
    axs[1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_competitiveness(res: dict, path: str) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    _bars(axs[0], res["kin_l1_tri"], TAB)
    axs[0].set_ylabel("Level-1 adsorbed fraction $f$")
    axs[0].set_title("(a) Kinetics-based ($q_e$, PSO)", loc="left", fontsize=9)
    axs[0].legend(ncol=3, frameon=False, fontsize=8, loc="upper right")
    ax = axs[1]
    cross = res["cross"]
    ax.axhspan(0.955, 1.01, color="#E6E6E6", zorder=0)
    for _, r in cross.iterrows():
        tri = r["System"].count("+") == 2
        ax.scatter(r["R_q iso (q_max)"], r["R_v (kinetics)"],
                   marker="^" if tri else "o", s=38, color=TAB[r["Metal"]],
                   edgecolor="#333333", linewidth=0.6, zorder=3)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.835, 1.005)
    ax.text(0.47, 0.990, "thermodynamic competition", ha="left", va="center",
            fontsize=6.5, color="#555555")
    ax.text(0.99, 0.905, "strong antagonism\n(rate + capacity/affinity)",
            ha="right", va="center", fontsize=6.5, color="#555555")
    ax.set_xlabel("$R_{q,\\mathrm{iso}}$ (isotherm capacity ratio)")
    ax.set_ylabel("$R_v$ (kinetic rate ratio)")
    ax.set_title("(b) Cross-axis classification", loc="left", fontsize=9)
    h_m = [Line2D([], [], marker="o", ls="", color=TAB[m], mec="#333333",
                  label=m) for m in METALS]
    h_s = [Line2D([], [], marker=mk, ls="", color="#999999", mec="#333333",
                  label=lbl) for mk, lbl in (("o", "Binary"), ("^", "Ternary"))]
    leg = ax.legend(handles=h_m, frameon=False, fontsize=7.5, loc="lower left",
                    bbox_to_anchor=(0.12, 0.0))
    ax.add_artist(leg)
    ax.legend(handles=h_s, frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_benchmark_curves(data: list, study: str, path: str) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, sol, ls, title in ((axs[0], "Mono", "-", "(a) Mono-element"),
                               (axs[1], "Tri", "--",
                                "(b) Ternary mixture (Pb+Cu+Cr)")):
        for s in data:
            if s["study"] != study or s["Solution"] != sol:
                continue
            c = COL_SIM[s["Metal"]]
            if study == "kinetics":
                x = s["x"]
                q = (s["C0"] - s["C"]) / s["AdsConc"]
                p = fit_model(model_second_order, x, q,
                              [q.max() * 1.1, 0.001], BOUNDS)["popt"]
                xx = np.linspace(0, x.max(), 300)
                yy = model_second_order(xx, *p)
            else:
                x = s["C"]
                q = (s["C0"] - s["C"]) / s["AdsConc"]
                m = (x > 0) & (q > 0)
                p = fit_model(langmuir, x[m], q[m],
                              [q[m].max() * 1.2, 1.0], BOUNDS)["popt"]
                xx = np.linspace(0, x.max() * 1.05, 300)
                yy = langmuir(xx, *p)
            ax.plot(xx, yy, ls, color=c, lw=1.4,
                    label=s["Metal"] if sol == "Mono" else None)
            ax.plot(x, q, "o", ms=4, mfc="white", mec=c, mew=1.1)
        ax.set_xlabel("$t$ (min)" if study == "kinetics" else "$C_e$ (mg L$^{-1}$)")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("$q(t)$ (mg g$^{-1}$)" if study == "kinetics"
                      else "$q_e$ (mg g$^{-1}$)")
    handles = [Line2D([], [], color=COL_SIM[m], lw=1.4, label=m) for m in METALS]
    axs[0].legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "output"))
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    out = lambda name: os.path.join(args.out, name)  # noqa: E731

    fig_hybrid("K", out("fig_kinetics_expPbCu.pdf"))
    fig_hybrid("I", out("fig_isotherms_expPbCu.pdf"))
    bench = load_benchmark()
    res = analyse(bench)
    fig_indicators(res, out("fig_indicators_pbcucr.pdf"))
    fig_competitiveness(res, out("fig_competitiveness_pbcucr.pdf"))
    fig_benchmark_curves(bench, "kinetics", out("fig_kinetics_pbcucr.pdf"))
    fig_benchmark_curves(bench, "isotherm", out("fig_isotherms_pbcucr.pdf"))
    print(f"wrote 6 figures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
