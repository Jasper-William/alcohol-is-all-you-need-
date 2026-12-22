# Alcohol Is All You Need — 大喝理论

**大喝理论：让你的大脑从焦虑中通过酒精得到充分的休息。**

An IEEE-format satirical paper.

**The Distiller Architecture for Human Anxiety Translation Under a Defective
Short-Horizon Objective** · Josiah C. Calloway and Jiachen Jiang

> A satirical paper typeset in IEEE conference format (not an IEEE publication; not peer reviewed). All data are synthetic; no real drinking experiment was conducted.

A formal, IEEEtran (conference mode) typesetting of the supplied outline,
expanded into a complete satirical research paper with extensive charts,
tables, discrete-choice / count / hazard models, and regression analysis.

## Disclosure (important)

This is a **satirical** paper. The Calloway Institute is fictional. **All
worker-level data are synthetic**, generated from the explicit
data-generating process in Appendix A of the paper (seed `20261222`).
No human subjects were recruited, no alcohol was administered, and no
estimate is a medical or behavioural finding about real people. The
"Alcohol" mechanism is a fictional shielding coefficient α ∈ [0, 1], not a
dose of ethanol. Real-world statistics cited in the introduction (Gallup,
WHO, WHO/ILO, AI-exposure and job-loss-fear studies) are from the referenced
sources; everything estimated in Section VI is arithmetic on simulated data,
by design, so that each estimator can be checked against the known truth.

## Deliverables

- `paper/Alcohol_Is_All_You_Need_IEEE.pdf` — final paper, 14 pages, US Letter,
  IEEE two-column conference format (`\documentclass[conference]{IEEEtran}`).
- `paper/main.tex` — LaTeX source (references are a manual IEEE-style
  bibliography in first-citation order).
- `paper/results_macros.tex`, `paper/table_*.tex` — generated numbers and
  table fragments; in-text statistics are inserted from these macros so the
  text cannot drift from the tables.
- `figures/fig1…fig11` — 11 figures (PDF + PNG): Distiller architecture,
  scaled dot-product / multi-head Alcohol, positional encoding, anxiety
  attention heatmap, horizon reversal, dose–response, regression forest
  plot, count-model fit + calibration, ablation, discrete-time hazard,
  translation + corporate parsing.
- `code/analysis.py` — single reproducible script (NumPy / SciPy / pandas /
  Matplotlib only) that generates the synthetic panel, estimates every
  model, and writes all figures, tables, macros, and results.
- `data/simulated_panel.csv.gz` — 28,800 simulated worker-weeks
  (2,400 workers × 12 weeks).
- `data/results.json` + CSVs — full coefficient vectors, fit statistics,
  descriptives, ablations, translation and parsing results.
- `outline.md` — the originating outline supplied by Taylor.

## Models estimated

- OLS with worker-clustered standard errors (evening / objective /
  next-morning / functioning), stacked horizon-interaction model,
  within-worker fixed effects.
- Binary logistic regression (decoder output "I'm fine", AUC reported).
- Proportional-odds ordinal logistic regression (temporary indifference).
- Poisson, negative-binomial (NB2), and zero-inflated Poisson count models
  (anxious intrusions), compared by AIC/BIC and calibration.
- Discrete-time hazard logistic model (Monday collapse; 22,817
  person-period observations, 968 events).
- Sleep mediation (product of coefficients, cluster bootstrap).
- Nine paired counterfactual ablations with common random numbers
  (Base, Big, w/o Alcohol, w/o Manager, w/o Rent, w/o AI News,
  + Paid Leave, + Financial Security, + All Structural).
- Human-translation benchmark (3,600 simulated sentence pairs/direction)
  and corporate constituency parsing (1,800 simulated statements).

## Headline numbers (synthetic)

- α → evening perceived anxiety: **−14.69** points; objective problems:
  **+1.25** (true effect 0; selection); next-morning anxiety: **+8.83**;
  functioning: **−8.51**. Horizon interaction: **+24.06**.
- "I'm fine" odds ratio for α: **8.53**; indifference OR: **10.97**;
  NB2 intrusion IRR: **1.414**; Monday-collapse hazard OR: **1.67**.
- Count fit: Poisson AIC 192,557; ZIP 186,921; **NB2 156,205**
  (overdispersion δ̂ = 0.441).
- Ablations: Base next-morning anxiety 53.3; w/o Alcohol 51.2 (evening
  worse, morning better); + All Structural **24.5** with α switched off.

## Reproduce

```bash
python3 code/analysis.py          # regenerates data, figures, tables, macros
cd paper && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

Requires a TeX distribution providing `IEEEtran.cls` (e.g. TeX Live
`texlive-publishers`) plus `booktabs`, `graphicx`, `amsmath`, `cite`,
`xcolor`, `url`, `textcomp`.
