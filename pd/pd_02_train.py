"""PD stage 2 — train, compare, calibrate and persist all PD models.

Reads  output/pd/pd_loans.parquet  (from pd_01_build_dataset.py) and writes:

  output/pd/models/*.joblib          fitted model objects
  output/pd/metrics.json             all metrics, all models, all splits
  output/pd/predictions_val.parquet  per-loan PDs on validation
  output/pd/predictions_test.parquet per-loan PDs on test (calibrated cols too)
  output/pd/logit_coefficients.csv   champion logit coefficients
  output/pd/lgbm_importance.csv      LightGBM gain importances
  output/pd/pdp_curves.csv           partial-dependence curves (logit + GBM)
  output/pd/term_structure.csv       hazard-model cumulative PD curves
  output/pd/hazard_age_profile.csv   fitted age (seasoning) profile

Usage: python pd_02_train.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence

sys.path.append(str(Path(__file__).resolve().parent.parent / "eda"))
import config  # noqa: E402

from dataset import FEATURES, NUM_FEATURES, PDDataset  # noqa: E402
from evaluation import Evaluator  # noqa: E402
from models import (CohortModel, HazardLogitPD, HistGBPD, LightGBMPD,  # noqa: E402
                    LogisticPD, PDModel, RandomForestPD, XGBoostPD)

PD_DIR = config.OUTPUT_DIR / "pd"
MODEL_DIR = PD_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PDP_FEATURES = ["borrower_credit_score", "oltv", "dti", "rate_spread"]
FICO_BANDS = [(0, 659, "<660"), (660, 719, "660-719"),
              (720, 779, "720-779"), (780, 900, "780+")]


def main():
    t0 = time.time()
    ev = Evaluator()
    ds = PDDataset(PD_DIR / "pd_loans.parquet")
    cohort = ds.build_cohort()
    tr, va, te = ds.split(cohort)
    print(f"cohort sample: train {len(tr):,} / val {len(va):,} / test {len(te):,}")

    splits_meta = {
        name: dict(n=len(d), defaults=int(d.target.sum()),
                   default_rate_pct=round(100 * d.target.mean(), 3),
                   vintages=f"{d.vintage_year.min()}-{d.vintage_year.max()}")
        for name, d in [("train", tr), ("validation", va), ("test", te)]
    }

    models = [CohortModel(), LogisticPD(), RandomForestPD(), HistGBPD(),
              LightGBMPD(), XGBoostPD()]
    results = {}
    preds_val = va[["loan_id", "vintage_year", "target"]].copy()
    preds_test = te[["loan_id", "vintage_year", "target"]].copy()

    for m in models:
        t = time.time()
        m.fit(tr[FEATURES], tr["target"])
        p_va = m.predict_pd(va[FEATURES])
        p_te = m.predict_pd(te[FEATURES])
        results[m.name] = dict(
            val=ev.metrics(va["target"], p_va),
            test=ev.metrics(te["target"], p_te),
            psi_train_test=ev.psi(m.predict_pd(tr[FEATURES]), p_te),
            fit_seconds=round(time.time() - t, 1),
        )
        preds_val[m.name] = p_va
        preds_test[m.name] = p_te
        print(f"{m.name:28s} val AUC {results[m.name]['val']['auc']:.4f}  "
              f"test AUC {results[m.name]['test']['auc']:.4f}  "
              f"[{results[m.name]['fit_seconds']}s]")

    # ---- isotonic calibration on validation for champion + best challenger
    ml_models = [m for m in models if not isinstance(m, (CohortModel,))]
    best_ml = max(ml_models, key=lambda m: results[m.name]["val"]["auc"])
    logit = next(m for m in models if isinstance(m, LogisticPD))
    for m in {best_ml, logit}:
        m.calibrate(va[FEATURES], va["target"])
        p_te = m.predict_pd(te[FEATURES])
        results[m.name]["test_calibrated"] = ev.metrics(te["target"], p_te)
        preds_test[f"{m.name} (cal.)"] = p_te
        # calibrated val predictions too (in-sample for the calibrator, but
        # keeps the vintage backtest on one consistent series)
        preds_val[f"{m.name} (cal.)"] = m.predict_pd(va[FEATURES])

    # ---- discrete-time hazard model (annual periods) ----------------------
    t = time.time()
    panel = ds.build_loan_years(max_years=10)
    ptr, pva, pte = ds.split(panel)
    hz = HazardLogitPD()
    hz.fit(ptr, ptr["target"])
    results[hz.name] = dict(
        loan_year_rows=dict(train=len(ptr), val=len(pva), test=len(pte)),
        val=ev.metrics(pva["target"], hz.predict_pd_rows(pva)),
        test=ev.metrics(pte["target"], hz.predict_pd_rows(pte)),
        fit_seconds=round(time.time() - t, 1),
    )
    # Within-60-months cumulative PD, comparable to the cohort models.
    p_te5 = hz.predict_pd(te[FEATURES], horizon_years=5)
    results[hz.name]["test_cumulative_60m"] = ev.metrics(te["target"], p_te5)
    preds_test[hz.name] = p_te5
    print(f"{hz.name}: hazard test AUC "
          f"{results[hz.name]['test']['auc']:.4f}, 60m-cum test AUC "
          f"{results[hz.name]['test_cumulative_60m']['auc']:.4f}")

    # Term structure by FICO band on test loans; fitted age profile.
    rows = []
    for lo, hi, lab in FICO_BANDS:
        sub = te[te.borrower_credit_score.between(lo, hi)][FEATURES]
        if len(sub) > 20_000:
            sub = sub.sample(20_000, random_state=0)
        cum = hz.term_structure(sub).mean(axis=0)
        rows += [dict(band=lab, year=y + 1, cum_pd=cum[y]) for y in range(10)]
    pd.DataFrame(rows).to_csv(PD_DIR / "term_structure.csv", index=False)

    ref = te[FEATURES].sample(min(len(te), 20_000), random_state=0)
    pd.DataFrame({
        "age_year": range(1, 11),
        "hazard": [float(np.mean(hz.hazard(ref, y))) for y in range(1, 11)],
    }).to_csv(PD_DIR / "hazard_age_profile.csv", index=False)

    # ---- model explanations ----------------------------------------------
    logit.coefficients().to_csv(PD_DIR / "logit_coefficients.csv",
                                header=["coef"])
    next(m for m in models if isinstance(m, LightGBMPD)).importances().to_csv(
        PD_DIR / "lgbm_importance.csv", header=["gain"])

    # ---- persist (before the PDP sweep, which is analysis-only) ------------
    for m in models + [hz]:
        m.save(MODEL_DIR / f"{m.name.replace(' ', '_').lower()}.joblib")
    preds_val.to_parquet(PD_DIR / "predictions_val.parquet", index=False)
    preds_test.to_parquet(PD_DIR / "predictions_test.parquet", index=False)

    pdp_rows = []
    sample = tr[FEATURES].sample(20_000, random_state=0)
    # sklearn partial_dependence refuses integer columns (implicit rounding).
    sample[NUM_FEATURES] = sample[NUM_FEATURES].astype("float64")
    for m in (logit, best_ml):
        for f in PDP_FEATURES:
            r = partial_dependence(m.pipe, sample, [f], kind="average",
                                   grid_resolution=25,
                                   response_method="predict_proba")
            pdp_rows += [dict(model=m.name, feature=f, x=float(x),
                              pd=float(p)) for x, p in
                         zip(r["grid_values"][0], r["average"][0])]
    pd.DataFrame(pdp_rows).to_csv(PD_DIR / "pdp_curves.csv", index=False)

    out = dict(
        horizon_months=ds.horizon,
        features=FEATURES,
        splits=splits_meta,
        models=results,
        best_ml=best_ml.name,
        champion="Logistic regression",
        runtime_s=round(time.time() - t0, 1),
    )
    (PD_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"done in {out['runtime_s']}s -> {PD_DIR}")


if __name__ == "__main__":
    main()
