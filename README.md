# Fannie Mae Single-Family Loan Performance — Credit Risk Analysis

End-to-end credit risk analysis on the Fannie Mae Single-Family Loan Performance
dataset: exploratory data analysis (EDA), probability-of-default (PD) modelling,
and compiled LaTeX reports.

> **Data not included.** The raw dataset (~935 GB, 104 quarterly files,
> 2000 Q1 – 2025 Q4) is stored on an external drive at `/mnt/e/fannie-mae/`
> and is excluded from this repository. See [Data](#data) below.

---

## Repository layout

```
documentation/   official Fannie Mae layout, glossary, tutorials
eda/             EDA pipeline
  build_schema.py          glossary xlsx → schema.py (113-field schema + enums)
  config.py                paths and sampling parameters
  common.py                head-sampling and parsing helpers
  eda_01_inventory.py      file census (head/tail only, ~1 min)
  eda_02_profile.py        field profiling + loan-level extraction (~20 min)
  eda_03_report_assets.py  LaTeX tables, figures, prose macros
  run_all.py               orchestrate all EDA steps
pd/              PD modelling pipeline
  pd_01_build_dataset.py   raw files → pd_loans.parquet with event timing
  dataset.py               PDDataset: target, features, OOT splits, hazard panel
  models.py                PDModel classes (see Models below)
  evaluation.py            Evaluator: AUC, KS, Brier, calibration, PSI
  pd_02_train.py           train, compare, calibrate, persist all models
  pd_03_report_assets.py   LaTeX tables, figures, macros
  run_all.py               orchestrate all PD steps
output/          generated CSV/JSON/Parquet artefacts; output/pd/ holds metrics
output/figures/  publication-ready PNG + PDF figures
report/          eda_report.tex, pd_report.tex → compiled PDFs
```

---

## Data

| Property | Value |
|---|---|
| Source | [Fannie Mae Single-Family Loan Performance Data](https://capitalmarkets.fanniemae.com/credit-risk-transfer/single-family-credit-risk-transfer/fannie-mae-single-family-loan-performance-data) |
| Coverage | 2000 Q1 – 2025 Q4 (104 quarterly files) |
| Size | ~935 GB uncompressed |
| Format | Pipe-delimited, no header row, 113 fields per row |
| Layout | `documentation/crt-file-layout-and-glossary.xlsx` |
| Location | External drive at `/mnt/e/fannie-mae/` (not in this repo) |
| Estimated rows | ~3.3 billion loan-month observations |

The raw data must be obtained directly from Fannie Mae and placed at the path
configured in `eda/config.py` (`DATA_DIR`). See `mount_commands.md` for the
WSL mount command used during development.

---

## Sampling strategy

A full sequential scan of ~935 GB at ~30 MB/s would take roughly 8 hours per
pipeline run, so the pipeline reads the **first N MB** (default 64 MB) of every
quarterly file. Because each file is sorted by `loan_id` — effectively a random
identifier — the head sample is an **unbiased random sample of complete loan
histories** for that acquisition vintage. Dataset-level totals (row counts,
volume) are estimated from exact file sizes and sampled mean line lengths.
Every number quoted in the report prose is generated programmatically via
`output/tables/stats_macros.tex`.

---

## Models

| Model | Type | Val AUC | Test AUC |
|---|---|---|---|
| Cohort baseline | Empirical FICO × LTV lookup | 0.719 | 0.704 |
| **Logistic regression** | L2-regularised (champion) | **0.744** | **0.740** |
| Random forest | Bagged trees | 0.755 | 0.747 |
| HistGradientBoosting | sklearn GBM | 0.751 | 0.739 |
| LightGBM | LightGBM | 0.739 | 0.733 |
| XGBoost | XGBoost | 0.752 | 0.742 |
| Discrete-time hazard logit | Loan-year expansion | 0.794* | 0.703* |

\* Hazard AUC is on the loan-year panel; cumulative 60-month AUC on loans is 0.737.

All models use a 60-month default horizon with out-of-time splits:
train 2000–2014, validation 2015–2017, test 2018–2020.
The **logistic regression** is designated champion because it has near-best
discriminatory power with stable calibration and low PSI across splits.

**Features (17):** `borrower_credit_score`, `oltv`, `cltv_gap`, `dti`,
`orig_rate`, `rate_spread`, `log_upb`, `orig_term`, `num_borrowers`, `mi_pct`,
`channel`, `loan_purpose`, `property_type`, `occupancy`, `first_time_buyer`,
`num_units_cat`, `state`.

---

## Quick start

```bash
pip install -r requirements.txt

# 1. EDA  (~20 min; add --mb 128 for a larger sample)
cd eda && python run_all.py

# 2. PD models  (~5 min)
cd ../pd && python run_all.py

# 3. Compile reports (run twice each for cross-references)
cd ../report
pdflatex eda_report.tex && pdflatex eda_report.tex
pdflatex pd_report.tex  && pdflatex pd_report.tex
```

Compiled PDFs: `report/eda_report.pdf`, `report/pd_report.pdf`.

---

## Dependencies

```
pandas>=2.0  numpy  pyarrow  matplotlib  openpyxl
scikit-learn>=1.4  lightgbm  xgboost  joblib
```

LaTeX compilation requires a standard TeX distribution (e.g. TeX Live or
MiKTeX) with `pdflatex` on `PATH`.

---

## What is tracked vs. excluded

| Path | Tracked | Reason |
|---|---|---|
| `eda/`, `pd/` Python source | Yes | Core analysis code |
| `documentation/` | Yes | Official layout docs |
| `output/*.csv`, `output/*.json` | Yes | Small summary artefacts |
| `output/figures/` (PNG + PDF) | Yes | Publication figures |
| `output/tables/` | Yes | LaTeX macros |
| `report/*.tex`, `report/*.pdf` | Yes | Report source + compiled output |
| `output/*.parquet`, `output/pd/*.parquet` | **No** | Large; reproducible |
| `*.joblib` / `*.pkl` | **No** | Model binaries; reproducible |
| Raw data (`/mnt/e/fannie-mae/`) | **No** | ~935 GB external drive |
| `__pycache__/`, LaTeX build files | **No** | Generated artefacts |
