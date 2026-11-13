# HMLab — Heavy-Metal Adsorption Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A [Streamlit](https://streamlit.io) application for the automated kinetic,
isotherm and competitiveness analysis of mono- and multi-element heavy-metal
batch adsorption experiments.

HMLab takes X-ray fluorescence (XRF) concentration reports and carries them
through the whole analytical chain without any programming: it parses the
experimental metadata from the filenames, computes adsorption capacities by
mass balance, fits kinetic and equilibrium isotherm models by nonlinear least
squares, reports every quantity on three reporting bases (mass, molar and
charge-equivalent), and derives a three-level set of competitiveness
indicators for multi-element datasets. Since v1.1 every fitted parameter
comes with its standard error, models are compared with AIC/AICc/BIC, and,
when replicates are present, bootstrap confidence intervals are propagated to
the ratios between metals.

Current version: **v1.1** (see [Changes in v1.1](#changes-in-v11)).

## Installation and use

```bash
pip install -r requirements.txt
streamlit run app.py
```

The application opens in your default browser. No account, server or
programming knowledge is required — point HMLab at a data folder or upload a
ZIP archive and work through the tabs.

Requires Python 3.10 or newer.

## Input data

Data are loaded from a folder or an uploaded ZIP archive. Two input modes are
supported and can be mixed freely in one analysis:

| Mode | One file per… | Format | Example |
|------|---------------|--------|---------|
| **1** | experimental point | XRF CSV report | `AK2Pb100Cu100M10BTO1t030R1.csv` |
| **2** | complete series | Excel workbook (metadata + data table) | `SK3PbCdCuM10BTO1.xlsx` |

Prefixes are `AK`/`SK` for kinetics and `AI`/`SI` for isotherms. All
experimental metadata — the metals present, their initial concentrations, the
adsorbent code and dosage, the contact time, the replica index and the
solution type — is encoded in the filename, using `p` as the decimal separator
(`6p6` = 6.6 g/L).

Multi-metal files are processed one metal at a time, keeping the solution type
(Mono / Bi / Tri) attached to each series, so the same metal measured alone and
measured in a mixture is never merged — that bookkeeping is what makes the
competitiveness indicators possible. The complete naming conventions and the
Mode 2 workbook layout are documented in the app's **Help** tab.

### Example datasets

All example datasets are in `hmlabfiles/`:

- `HIB_CuPb_hybrid_MODE2/` (and the same four workbooks zipped in
  `HIB_CuPb_hybrid_MODE2.zip`) — the **hybrid Cu/Pb dataset** of Section 3.1
  of the SoftwareX article, Mode 2: mono-element Cu and Pb kinetic series
  (C₀ = 250 mg/L, 0–240 min) and isotherm series (C₀ = 10–350 mg/L) on the
  HIB resin at 6.6 g/L, three replicates per point. Replicate R1 is the
  measured value (UESC) where available; R2/R3 are simulated replicates
  (CV 5–10 %), as recorded in each workbook's metadata and *ORIGEM_DADOS*
  sheet.
- `Ads PbCuCr Modo2.zip`, `Ads _PbCuCr-Modo1.zip` — the **simulated Pb/Cu/Cr
  benchmark** of Section 3.2 (three mono-element, three binary and one ternary
  series, kinetics and isotherms; Mode 2 and Mode 1 give identical results).
- `SK/SI … PbCdCu-MODO2.zip`, `Ads Tri-bi-mono PbCdCu-MODO1.zip` — a second
  simulated benchmark (Pb/Cd/Cu).

## Reporting bases — the "Base" selector

Concentrations always enter in mg/L, and every tab can reproject the results
onto three bases: **Mass** (mg/L · mg/g), **Mol** (mmol/L · mmol/g) and
**Charge** (meq/L · meq/g). Conversions use the IUPAC standard atomic weights
and ionic charges in `data/iupac_molar_masses.csv` (keyed by symbol, and
extendable with custom species — see `data/README.md`).

Every model is fitted **once**, on the mass basis, and the parameters are
reprojected algebraically onto the other bases. Switching the basis therefore
never re-runs the experiment, and the dimensionless indicators are identical on
all three bases.

The choice of basis matters physically: comparing metals by mass answers *how
much contaminant was removed*, whereas comparing them by mole answers *how many
adsorption sites were occupied* — and the two can rank the same metals in
opposite orders.

## Analysis

**Kinetics** — up to seven models: pseudo-first-order, pseudo-second-order,
Elovich, Avrami fractionary, pseudo-*n*th-order, intraparticle diffusion and
its segmented extension. **Isotherms** — up to seven models: Langmuir,
Freundlich, Sips, Tóth, Halsey, Harkins–Jura and Janovics. All are fitted by
bounded nonlinear least squares (`scipy.optimize.curve_fit`), reported with
*R*² and mean absolute error, and accompanied by linearised diagnostic plots.

### Uncertainty and model selection (v1.1)

- **Replicates** are averaged per point; Cₜ/Cₑ std, q std and %R std are the
  standard deviations *between replicates*, and the mean instrument SD of the
  replicate files is reported separately (`Cₜ std instr`, `Ce_std_instr`).
- **Standard errors** of every parameter, from the covariance of the
  nonlinear least-squares fit, reprojected to the molar and charge bases.
- **AIC, AICc and BIC** (K = parameters + 1) for every model, and a per-series
  *Model selection* table with ΔAICc, Akaike weights and ΔBIC across the
  default and the user-selected optional models.
- **Bootstrap confidence intervals** (default 2000 resamples, seed 42, 95 %)
  for the PFO, PSO, Langmuir and Freundlich parameters, obtained by
  resampling the replicates of every point; the bootstrap distributions are
  propagated to **ratios between series** (between metals, within a mixture,
  and mixture/mono R_q, R_K), with P(ratio > 1).
- **Effective ionic charges**: the nominal |z| used by the Charge basis can be
  replaced by a user-defined effective charge (e.g. from a speciation
  calculation) in the sidebar.

All settings are in the sidebar panels *📏 Uncertainty & model selection* and
*⚛️ Effective ionic charges*; everything is included in the TXT report and in
the CSV exports (`*_parameter_uncertainty_*`, `*_ratios_*`,
`*_model_selection.csv`).

### Competitiveness indicators

Following the implicit-competition approach — each metal is fitted with the
same single-component models inside each matrix, and competition is read
afterwards by comparing the fitted parameters between matrices:

- **Level 1** — within one mixture: adsorbed fractions (mass / mol / charge),
  distribution coefficients *K*_d, selectivity factors α, rankings.
- **Level 2** — mixture versus mono-element reference: capacity ratio *R*_q and
  suppression *S*_q, rate ratios *R*_k1 / *R*_k2 / *R*_v / *R*_h, half-time
  *t*½, affinity ratio *R*_K, favourability *R*_L.
- **Level 3** — pairwise, in binary matrices: suppression *S*_i(j), competitor
  ranking, pair dominance, binary→ternary cooperativity *C*_i.
- **Cross-axis** — kinetics against isotherm, classifying the competition as
  kinetic, thermodynamic, strong antagonism or synergy.

## Tabs

| Tab | Purpose |
|-----|---------|
| **Kinetics** | Model fitting, linearised diagnostics, grouped Mono/Bi/Tri comparisons |
| **Isotherms** | Model fitting, linearised diagnostics, grouped Mono/Bi/Tri comparisons |
| **Indicators** | The three-level competitiveness framework and its figures |
| **Download Results** | Plain-text report and CSV export of every table and plotted quantity |
| **Help** | Full documentation, naming conventions and the searchable IUPAC table |

## Project layout

```
app.py              entry point (data source, sidebar, tab layout)
utils.py            Mode 1 parsers, XRF CSV reader, kinetic models
mode2.py            Mode 2 workbook parser/reader
units.py            IUPAC lookup table + Mass/Mol/Charge conversion,
                    user-defined effective charges
uncertainty.py      standard errors, AIC/AICc/BIC, bootstrap, ratios (v1.1)
uncertainty_ui.py   Streamlit glue for uncertainty.py (cached bootstrap)
version.py          version string
indicators.py       competitiveness indicators (Levels 1-3, cross-axis)
plots.py            grouped Mono/Bi/Tri comparison plots
indicator_plots.py  competitiveness figures
exports.py          downloadable tables for any reporting basis
tabs/               one module per tab
data/               iupac_molar_masses.csv (Z = 1-92, extendable)
hmlabfiles/         example datasets (hybrid Cu/Pb, Pb/Cu/Cr and Pb/Cd/Cu benchmarks)
validation/         scripts that reproduce the article and test robustness
figures/            scripts that regenerate the article figures
```

## Validation

```bash
python validation/reproduce_article.py   # runs the app headless on the hybrid
                                         # Cu/Pb dataset and checks Tables 3–4,
                                         # the bootstrap ratios and the
                                         # replicate-SD definitions
python validation/noise_robustness.py    # Monte Carlo (N = 500 per level) of the
                                         # Pb/Cu/Cr competitiveness analysis
                                         # under 1–10 % concentration noise
```

Results of both scripts are stored in `validation/results/`.

## Article figures

```bash
pip install matplotlib                    # only needed for the figure scripts
python figures/make_article_figures.py    # Figs. 1, 2, 4, 5, 6 of the article
python figures/make_fig_architecture.py   # Fig. 3 (software architecture)
```

Both scripts write to `figures/output/`. The data figures are computed from
`hmlabfiles/` with HMLab's own reader, fits and indicators.

## Changes in v1.1

- Parameter standard errors, AIC/AICc/BIC and a model-selection table
  (Kinetics and Isotherms tabs, report and CSV exports).
- Bootstrap confidence intervals of the replicates and their propagation to
  ratios between series.
- User-defined effective ionic charges for the Charge basis.
- Kinetics "Averaged data": `Cₜ std` is now the SD between replicates (as
  `q std`, and as `Cₑ std` in the isotherms); the mean instrument SD moved to
  the new `Cₜ std instr` column (`Ce_std_instr` for isotherms). Fitted
  parameters and indicators are unchanged.
- Hybrid Cu/Pb example dataset, `validation/` and `figures/` scripts.

## Citing HMLab

If you use HMLab in your research, please cite the accompanying SoftwareX
article:

> F. Suñol, F. G. Velasco, J. E. Garcia, *HMLab: a Streamlit application for
> the automated kinetic, isotherm and competitiveness analysis of mono- and
> multi-element heavy-metal batch adsorption experiments*, SoftwareX (2026).

## Contributing

Bug reports, feature requests and pull requests are welcome via the GitHub
issue tracker. The modular architecture makes it straightforward to add new
kinetic or isotherm models, instrument parsers, or indicators.

## License

Released under the MIT License — see [LICENSE](LICENSE).
