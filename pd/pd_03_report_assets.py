"""PD stage 3 — tables, figures and prose macros for report/pd_report.tex.

Consumes the artifacts written by pd_02_train.py in output/pd/ and writes
LaTeX fragments to output/pd/tables/ and figures to output/pd/figures/.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / "eda"))
import config  # noqa: E402

from evaluation import Evaluator  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False,
})
C = plt.get_cmap("tab10").colors

PD_DIR = config.OUTPUT_DIR / "pd"
TAB = PD_DIR / "tables"
FIG = PD_DIR / "figures"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

MODEL_ORDER = ["Cohort baseline", "Logistic regression", "Random forest",
               "HistGradientBoosting", "LightGBM", "XGBoost"]
MODEL_COLOR = dict(zip(MODEL_ORDER, [C[7], C[0], C[2], C[4], C[1], C[3]]))


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("$", r"\$"), ("#", r"\#"), ("_", r"\_")]:
        s = s.replace(a, b)
    return s


def num(x, dec=0):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:,.{dec}f}"


def tabular(cols, header, rows):
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_tex(name, body):
    (TAB / name).write_text(body)
    print(f"wrote tables/{name}")


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def main():
    ev = Evaluator()
    M = json.loads((PD_DIR / "metrics.json").read_text())
    pv = pd.read_parquet(PD_DIR / "predictions_val.parquet")
    pt = pd.read_parquet(PD_DIR / "predictions_test.parquet")
    coefs = pd.read_csv(PD_DIR / "logit_coefficients.csv", index_col=0)["coef"]
    imp = pd.read_csv(PD_DIR / "lgbm_importance.csv", index_col=0)["gain"]
    pdp = pd.read_csv(PD_DIR / "pdp_curves.csv")
    ts = pd.read_csv(PD_DIR / "term_structure.csv")
    age_prof = pd.read_csv(PD_DIR / "hazard_age_profile.csv")

    best_ml = M["best_ml"]
    champion = M["champion"]
    best_cal = f"{best_ml} (cal.)"
    champ_cal = f"{champion} (cal.)"
    hz_name = "Discrete-time hazard logit"

    # ---------------- tables ------------------------------------------------
    rows = [[s.capitalize(), d["vintages"], num(d["n"]), num(d["defaults"]),
             num(d["default_rate_pct"], 2)]
            for s, d in M["splits"].items()]
    write_tex("tab_pd_splits.tex", tabular(
        "llrrr", ["Split", "Vintages", "Loans", "Defaults", r"Default rate (\%)"],
        rows))

    def mrow(name, label, key):
        d = M["models"][name].get(key)
        if d is None:
            return None
        return [label, num(d["auc"], 4), num(d["gini"], 3), num(d["ks"], 3),
                num(d["brier"] * 100, 3), num(d["logloss"], 4),
                num(d["pred_obs_ratio"], 2)]

    rows = []
    for split, key in [("Validation (2015--17)", "val"), ("Test (2018--20)", "test")]:
        rows.append([rf"\multicolumn{{7}}{{l}}{{\emph{{{split}}}}}"])
        for name in MODEL_ORDER:
            rows.append(mrow(name, name, key))
        if key == "test":
            rows.append(mrow(hz_name, hz_name + " (60m cum.)",
                             "test_cumulative_60m"))
    rows.append([r"\multicolumn{7}{l}{\emph{Test, after isotonic calibration "
                 r"on validation}}"])
    rows.append(mrow(champion, champion, "test_calibrated"))
    rows.append(mrow(best_ml, best_ml, "test_calibrated"))
    rows = [r for r in rows if r is not None]
    body = tabular("lrrrrrr",
                   ["Model", "AUC", "Gini", "KS", r"Brier ($\times$100)",
                    "Log-loss", "Pred/Obs"], rows)
    write_tex("tab_pd_models.tex", body)

    # PSI table
    rows = [[name, num(M["models"][name]["psi_train_test"], 3)]
            for name in MODEL_ORDER]
    write_tex("tab_pd_psi.tex", tabular(
        "lr", ["Model", "Score PSI (train $\\rightarrow$ test)"], rows))

    # logit coefficients (top 18 by |coef|)
    cl = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
    rows = []
    for feat, v in cl.head(18).items():
        feat = feat.replace("num__", "").replace("cat__", "")
        rows.append([rf"\texttt{{{esc(feat)}}}", num(v, 3),
                     num(np.exp(v), 3)])
    write_tex("tab_pd_logit_coefs.tex", tabular(
        "lrr", ["Feature (standardized / one-hot)", "Coefficient",
                "Odds ratio"], rows))

    # GBM importances
    rows = [[rf"\texttt{{{esc(f)}}}", num(100 * v / imp.sum(), 1)]
            for f, v in imp.items()]
    write_tex("tab_pd_importance.tex", tabular(
        "lr", ["Feature", r"Share of total gain (\%)"], rows))

    # decile band table for calibrated best ML on test
    bt = ev.band_table(pt["target"], pt[best_cal].values)
    rows = [[str(r.band), num(r.n), num(100 * r.mean_pd, 2),
             num(100 * r.obs_rate, 2),
             f"{num(100 * r.min_pd, 2)}--{num(100 * r.max_pd, 2)}"]
            for r in bt.itertuples()]
    write_tex("tab_pd_bands.tex", tabular(
        "lrrrr", ["Decile", "Loans", r"Mean PD (\%)", r"Observed (\%)",
                  r"PD range (\%)"], rows))

    # vintage backtest table (val + test, champion cal. & best ml cal.)
    allp = pd.concat([pv, pt], ignore_index=True)
    g = allp.groupby("vintage_year").agg(
        n=("target", "size"), obs=("target", "mean"),
        p_logit=(champ_cal, "mean"), p_ml=(best_cal, "mean"))
    rows = [[str(y), num(r.n), num(100 * r.obs, 2), num(100 * r.p_logit, 2),
             num(100 * r.p_ml, 2)] for y, r in g.iterrows()]
    write_tex("tab_pd_vintage_backtest.tex", tabular(
        "lrrrr", ["Vintage", "Loans", r"Observed (\%)",
                  rf"{champion} (\%)", rf"{best_ml} (\%)"], rows))

    # ---------------- figures ----------------------------------------------
    # ROC, validation + test
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), layout="constrained")
    for ax, df, split in [(axes[0], pv, "Validation"), (axes[1], pt, "Test")]:
        for name in MODEL_ORDER:
            fpr, tpr = ev.roc_points(df["target"], df[name].values)
            auc = M["models"][name]["val" if split == "Validation" else "test"]["auc"]
            ax.plot(fpr, tpr, lw=1.4, color=MODEL_COLOR[name],
                    label=f"{name} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(f"{split} vintages", fontsize=9)
        ax.set_xlabel("False positive rate")
        ax.legend(fontsize=6.5, loc="lower right")
    axes[0].set_ylabel("True positive rate")
    savefig(fig, "fig_pd_roc")

    # calibration (reliability) on test: raw vs calibrated
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained")
    for ax, name, cal in [(axes[0], champion, champ_cal),
                          (axes[1], best_ml, best_cal)]:
        for col, lab, color in [(name, "raw", C[0]), (cal, "calibrated", C[3])]:
            bt_ = ev.band_table(pt["target"], pt[col].values, n_bands=12)
            ax.plot(100 * bt_.mean_pd, 100 * bt_.obs_rate, "-o", ms=3.5,
                    color=color, label=lab)
        lim = 100 * max(pt[name].quantile(0.999), pt["target"].mean() * 4)
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Mean predicted PD (%)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Observed default rate (%)")
    savefig(fig, "fig_pd_calibration")

    # score distributions by class (best ML calibrated, log x)
    fig, ax = plt.subplots(figsize=(7, 3))
    p = pt[best_cal].values
    bins = np.logspace(np.log10(max(p.min(), 1e-5)), 0, 60)
    ax.hist(p[pt.target == 0], bins=bins, alpha=0.6, color=C[0],
            label="Non-default", density=True)
    ax.hist(p[pt.target == 1], bins=bins, alpha=0.6, color=C[3],
            label="Default", density=True)
    ax.set_xscale("log")
    ax.set_xlabel(f"Predicted 60-month PD — {best_ml} (calibrated), test set")
    ax.set_ylabel("Density")
    ax.legend()
    savefig(fig, "fig_pd_score_dist")

    # feature effects: GBM importance + |logit| coefficients
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), layout="constrained")
    s = (100 * imp / imp.sum()).head(12)[::-1]
    axes[0].barh(s.index, s.values, color=C[1])
    axes[0].set_xlabel("LightGBM share of gain (%)")
    cl12 = cl.head(12)[::-1]
    names = [f.replace("num__", "").replace("cat__", "") for f in cl12.index]
    axes[1].barh(names, cl12.values,
                 color=[C[3] if v > 0 else C[0] for v in cl12.values])
    axes[1].set_xlabel("Logistic coefficient (standardized)")
    axes[1].axvline(0, color="k", lw=0.8)
    for ax in axes:
        ax.tick_params(labelsize=7.5)
    savefig(fig, "fig_pd_effects")

    # partial dependence 2x2
    LABELS = {"borrower_credit_score": "Borrower credit score",
              "oltv": "Original LTV (%)", "dti": "DTI (%)",
              "rate_spread": "Note-rate spread vs vintage (pp)"}
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5), layout="constrained")
    for ax, feat in zip(axes.flat, pdp.feature.unique()):
        for mname, color in [(champion, C[0]), (best_ml, C[1])]:
            d = pdp[(pdp.model == mname) & (pdp.feature == feat)]
            ax.plot(d.x, 100 * d["pd"], lw=1.6, color=color, label=mname)
        ax.set_xlabel(LABELS.get(feat, feat))
        ax.set_ylabel("Partial PD (%)")
        ax.legend(fontsize=7)
    savefig(fig, "fig_pd_pdp")

    # vintage backtest
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(g.index, 100 * g.obs, color=C[7], alpha=0.6, label="Observed")
    ax.plot(g.index, 100 * g.p_logit, "-o", ms=4, color=C[0], label=champion)
    ax.plot(g.index, 100 * g.p_ml, "-o", ms=4, color=C[1], label=best_ml)
    test_start = int(M["splits"]["test"]["vintages"].split("-")[0])
    ax.axvline(test_start - 0.5, color="k", lw=0.8, ls=":")
    ax.text(test_start - 0.45, ax.get_ylim()[1] * 0.92, "test →", fontsize=8)
    ax.set_xlabel("Acquisition vintage year (validation + test)")
    ax.set_ylabel("60-month default rate (%)")
    ax.legend(fontsize=8)
    savefig(fig, "fig_pd_vintage_backtest")

    # term structure + age profile
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
    for (band, d), color in zip(ts.groupby("band", sort=False), C):
        axes[0].plot(d.year, 100 * d.cum_pd, "-o", ms=3, color=color, label=band)
    axes[0].set_xlabel("Years since origination")
    axes[0].set_ylabel("Cumulative PD (%)")
    axes[0].legend(title="Credit-score band", fontsize=7.5)
    axes[1].plot(age_prof.age_year, 100 * age_prof.hazard, "-o", ms=4, color=C[3])
    axes[1].set_xlabel("Year of loan life")
    axes[1].set_ylabel("Annual default hazard (%)")
    savefig(fig, "fig_pd_term_structure")

    # ---------------- macros ------------------------------------------------
    mm = M["models"]
    stats = dict(
        HorizonMonths=str(M["horizon_months"]),
        NFeatures=str(len(M["features"])),
        TrainN=num(M["splits"]["train"]["n"]),
        TrainRate=num(M["splits"]["train"]["default_rate_pct"], 2),
        ValN=num(M["splits"]["validation"]["n"]),
        ValRate=num(M["splits"]["validation"]["default_rate_pct"], 2),
        TestN=num(M["splits"]["test"]["n"]),
        TestRate=num(M["splits"]["test"]["default_rate_pct"], 2),
        BestML=best_ml,
        CohortAUCVal=num(mm["Cohort baseline"]["val"]["auc"], 3),
        CohortAUCTest=num(mm["Cohort baseline"]["test"]["auc"], 3),
        LogitAUCVal=num(mm[champion]["val"]["auc"], 3),
        LogitAUCTest=num(mm[champion]["test"]["auc"], 3),
        LogitKSTest=num(mm[champion]["test"]["ks"], 3),
        BestMLAUCVal=num(mm[best_ml]["val"]["auc"], 3),
        BestMLAUCTest=num(mm[best_ml]["test"]["auc"], 3),
        BestMLKSTest=num(mm[best_ml]["test"]["ks"], 3),
        LogitPredObsRaw=num(mm[champion]["test"]["pred_obs_ratio"], 2),
        BestMLPredObsRaw=num(mm[best_ml]["test"]["pred_obs_ratio"], 2),
        LogitPredObsCal=num(mm[champion]["test_calibrated"]["pred_obs_ratio"], 2),
        BestMLPredObsCal=num(mm[best_ml]["test_calibrated"]["pred_obs_ratio"], 2),
        HazardAUCTest=num(mm[hz_name]["test"]["auc"], 3),
        HazardCumAUCTest=num(mm[hz_name]["test_cumulative_60m"]["auc"], 3),
        LoanYearsTrain=num(mm[hz_name]["loan_year_rows"]["train"]),
        MaxPSI=num(max(mm[n]["psi_train_test"] for n in MODEL_ORDER), 3),
        AUCGapTest=num(mm[best_ml]["test"]["auc"] - mm[champion]["test"]["auc"], 3),
    )
    with open(TAB / "pd_stats_macros.tex", "w") as fh:
        fh.write("% AUTO-GENERATED by pd_03_report_assets.py\n")
        for k, v in stats.items():
            fh.write(f"\\newcommand{{\\Pd{k}}}{{{v}}}\n")
    (PD_DIR / "pd_stats.json").write_text(json.dumps(stats, indent=2))
    print("wrote tables/pd_stats_macros.tex")


if __name__ == "__main__":
    main()
