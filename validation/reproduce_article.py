#!/usr/bin/env python3
"""
validation/reproduce_article.py — reproduce the numbers of Section 3.1 of the
SoftwareX article (hybrid Cu/Pb dataset, Tables 3–4) by running the HMLab app
itself, headless, and check the v1.1 acceptance tests.

The script drives ``app.py`` with Streamlit's ``AppTest`` (no browser), points
the data folder at ``hmlabfiles/HIB_CuPb_hybrid_MODE2``, and reads the results
from the session state exactly as the Download tab does.  It then checks:

* the point estimates, standard errors and AICc/BIC of Tables 3–4;
* the bootstrap ratios quoted in the text (molar Cu/Pb, kinetics and
  isotherms) and the poorly constrained Cu rate constant k₁;
* the "Cₜ std" correction (protocol 4): between-replicate SD for Cₜ/Cₑ, the
  instrument SD in separate columns, and q std × dose = Cₜ std.

Usage (from the repository root)::

    python validation/reproduce_article.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from streamlit.testing.v1 import AppTest  # noqa: E402

DATA = os.path.join(ROOT, "hmlabfiles", "HIB_CuPb_hybrid_MODE2")
FAILS: list[str] = []


def half_ulp(x: float) -> float:
    """Half a unit of the last digit of a value printed with 2–3 significant
    figures, i.e. the rounding tolerance of a number quoted in the article."""
    s = f"{x:g}"
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10 ** (-dec) + 1e-12


def check(name: str, value, expected, tol: float) -> None:
    ok = value is not None and np.isfinite(value) and abs(value - expected) <= tol
    print(f"  [{'ok' if ok else 'FAIL'}] {name:<46} {value:>12.5g}   (expected {expected:g} ± {tol:g})")
    if not ok:
        FAILS.append(name)


def main() -> int:
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=900)
    at.run()
    at.text_input(key="exp_input").set_value(DATA)
    at.run()
    if at.exception:
        for e in at.exception:
            print("EXCEPTION:", e.message)
        return 2

    from exports import ratio_table, uncertainty_table
    kin = at.session_state["kin_results"]
    iso = at.session_state["iso_results"]

    def unc(res, study, basis, metal, model, par):
        t = uncertainty_table(res, study, basis)
        r = t[(t.Metal == metal) & (t.Model == model) & (t.Parameter == par)].iloc[0]
        return r

    def ic(res, metal, model, col):
        sel = res["model_selection"]
        return float(sel[sel.Series.str.startswith(metal) & (sel.Model == model)][col].iloc[0])

    print("Table 3 — kinetics (mass and molar bases)")
    for metal, model, par, basis, val, se in (
            ("Cu", "PFO", "qe", "mg", 12.04, 0.37), ("Cu", "PFO", "k1", "mg", 2.20, 0.96),
            ("Cu", "PSO", "qe", "mg", 12.31, 0.38), ("Cu", "PSO", "k2", "mg", 0.331, 0.196),
            ("Pb", "PFO", "qe", "mg", 29.22, 0.86), ("Pb", "PFO", "k1", "mg", 1.54, 0.47),
            ("Pb", "PSO", "qe", "mg", 30.17, 0.77), ("Pb", "PSO", "k2", "mg", 0.0770, 0.0270),
            ("Cu", "PFO", "qe", "mol", 0.1895, 0.0059), ("Pb", "PFO", "qe", "mol", 0.1410, 0.0042),
            ("Cu", "PSO", "qe", "mol", 0.1937, 0.0059), ("Cu", "PSO", "k2", "mol", 21.0, 12.5),
            ("Pb", "PSO", "qe", "mol", 0.1456, 0.0037), ("Pb", "PSO", "k2", "mol", 16.0, 5.6)):
        r = unc(kin, "kinetics", basis, metal, model, par)
        check(f"{metal} {model} {par} [{basis}]", r.Value, val, half_ulp(val))
        check(f"{metal} {model} SE({par}) [{basis}]", r.SE, se, half_ulp(se))
    for metal, model, r2, aicc, bic in (("Cu", "PFO", 0.887, 12.0, 11.1), ("Cu", "PSO", 0.908, 9.4, 8.4),
                                        ("Pb", "PFO", 0.900, 33.6, 32.6), ("Pb", "PSO", 0.939, 27.1, 26.1)):
        check(f"{metal} {model} R²", ic(kin, metal, model, "R2"), r2, 6e-4)
        check(f"{metal} {model} AICc", ic(kin, metal, model, "AICc"), aicc, 0.06)
        check(f"{metal} {model} BIC", ic(kin, metal, model, "BIC"), bic, 0.06)

    print("Table 4 — isotherms (mass and molar bases)")
    for metal, model, par, basis, val, se in (
            ("Cu", "Langmuir", "q_max", "mg", 11.08, 0.70), ("Cu", "Langmuir", "K_L", "mg", 0.0960, 0.0324),
            ("Cu", "Freundlich", "K_F", "mg", 3.47, 1.14), ("Cu", "Freundlich", "n", "mg", 4.73, 1.55),
            ("Pb", "Langmuir", "q_max", "mg", 44.70, 3.06), ("Pb", "Langmuir", "K_L", "mg", 0.0423, 0.0079),
            ("Pb", "Freundlich", "K_F", "mg", 4.79, 0.77), ("Pb", "Freundlich", "n", "mg", 2.20, 0.19),
            ("Cu", "Langmuir", "q_max", "mol", 0.174, 0.011), ("Cu", "Langmuir", "K_L", "mol", 6.10, 2.06),
            ("Pb", "Langmuir", "q_max", "mol", 0.216, 0.015), ("Pb", "Langmuir", "K_L", "mol", 8.76, 1.64),
            ("Cu", "Freundlich", "K_F", "mol", 0.132, 0.011), ("Pb", "Freundlich", "K_F", "mol", 0.261, 0.017)):
        r = unc(iso, "isotherms", basis, metal, model, par)
        check(f"{metal} {model} {par} [{basis}]", r.Value, val, half_ulp(val))
        check(f"{metal} {model} SE({par}) [{basis}]", r.SE, se, half_ulp(se))
    for metal, model, r2, aicc, bic in (("Cu", "Langmuir", 0.879, 12.4, 9.4), ("Cu", "Freundlich", 0.651, 23.0, 19.9),
                                        ("Pb", "Langmuir", 0.977, 22.0, 18.9), ("Pb", "Freundlich", 0.968, 25.3, 22.2)):
        check(f"{metal} {model} R²", ic(iso, metal, model, "R2"), r2, 6e-4)
        check(f"{metal} {model} AICc", ic(iso, metal, model, "AICc"), aicc, 0.06)
        check(f"{metal} {model} BIC", ic(iso, metal, model, "BIC"), bic, 0.06)

    for s_ in iso["series"]:
        check(f"{s_['Metal']} Langmuir R_L", s_["langmuir"]["RL"],
              {"Cu": 0.029, "Pb": 0.063}[s_["Metal"]], half_ulp(0.029))

    print("Section 3.1 — bootstrap ratios and intervals")
    rkm = ratio_table(kin["series"], "kinetics", "mg")
    check("kinetics qe(PSO) Pb/Cu, mass (2.5-fold)",
          1.0 / rkm[rkm.Parameter == "qe (PSO)"].iloc[0].Ratio, 2.5, 0.05)
    rim = ratio_table(iso["series"], "isotherms", "mg")
    check("isotherm q_max Pb/Cu, mass (4.0-fold)",
          1.0 / rim[rim.Parameter == "q_max (Langmuir)"].iloc[0].Ratio, 4.0, 0.05)
    rk = ratio_table(kin["series"], "kinetics", "mol")
    rk = rk[rk.Parameter == "qe (PSO)"].iloc[0]
    check("kinetics qe(PSO) Cu/Pb, molar", rk.Ratio, 1.33, 0.005)
    check("  95% CI low", rk["CI 95% low"], 1.26, 0.006)
    check("  95% CI high", rk["CI 95% high"], 1.40, 0.006)
    check("  P(Cu > Pb) over the resamples", rk["P(ratio > 1)"], 1.0, 0.0)
    ri = ratio_table(iso["series"], "isotherms", "mol")
    ri = ri[ri.Parameter == "q_max (Langmuir)"].iloc[0]
    check("isotherm q_max Cu/Pb, molar", ri.Ratio, 0.81, 0.005)
    check("  95% CI low", ri["CI 95% low"], 0.72, 0.006)
    check("  95% CI high", ri["CI 95% high"], 0.91, 0.006)
    r = unc(kin, "kinetics", "mg", "Cu", "PFO", "k1")
    check("Cu k1 95% CI low (min⁻¹)", r["CI 95% low"], 1.2, 0.06)
    check("Cu k1 95% CI high (min⁻¹)", r["CI 95% high"], 24.0, 1.0)

    print("Protocol 4 — between-replicate Cₜ/Cₑ std (mass basis)")
    a = kin["avg_df"]
    for metal, t, mean, sd, instr, qsd in (("Cu", 0, 249.66667, 5.13160, 1.66667, 0.777515),
                                           ("Cu", 1, 179.0, 13.0, 1.0, 1.969697),
                                           ("Pb", 1, 94.4, 8.6, 0.76667, 1.303030)):
        r = a[(a.Metal == metal) & (a["t (min)"] == t)].iloc[0]
        check(f"kin {metal} t={t}: Cₜ mean", r["Cₜ (mg/L)"], mean, 1e-4)
        check(f"kin {metal} t={t}: Cₜ std (between reps)", r["Cₜ std (mg/L)"], sd, 1e-4)
        check(f"kin {metal} t={t}: Cₜ std instr", r["Cₜ std instr (mg/L)"], instr, 1e-4)
        check(f"kin {metal} t={t}: q std", r["q std"], qsd, 1e-5)
    b = iso["avg_df"]
    for metal, c0, mean, sd, instr, qsd in (("Cu", 30, 7.12667, 0.41501, 0.21, 0.062881),
                                            ("Pb", 350, 106.9, 10.15037, 0.93333, 1.537935)):
        r = b[(b.Metal == metal) & (b["N (mg/L)"] == c0)].iloc[0]
        check(f"iso {metal} C0={c0}: Cₑ mean", r["Cₑ (mg/L)"], mean, 1e-4)
        check(f"iso {metal} C0={c0}: Cₑ std (between reps)", r["Ce_std"], sd, 1e-4)
        check(f"iso {metal} C0={c0}: Cₑ std instr", r["Ce_std_instr"], instr, 1e-4)
        check(f"iso {metal} C0={c0}: qₑ std", r["qe_std"], qsd, 1e-5)
    dev = max(float(np.nanmax(np.abs(a["q std"] * 6.6 - a["Cₜ std (mg/L)"]))),
              float(np.nanmax(np.abs(b["qe_std"] * 6.6 - b["Ce_std"]))))
    check("max |q std × 6.6 − C std| over all points", dev, 0.0, 1e-3)

    print()
    if FAILS:
        print(f"{len(FAILS)} check(s) FAILED: {', '.join(FAILS)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
