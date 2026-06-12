"""Evaluator — discrimination, calibration and stability metrics for PD models.

Metrics follow the validation standards in the modeling guide (§7):
discrimination (AUC, Gini, KS), probability quality (Brier, log-loss),
calibration (calibration-in-the-large, decile tables), and population
stability (PSI of score distributions across time).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


class Evaluator:

    @staticmethod
    def metrics(y, p):
        y = np.asarray(y)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        return dict(
            n=int(len(y)),
            default_rate=float(y.mean()),
            mean_pd=float(np.mean(p)),
            auc=float(auc),
            gini=float(2 * auc - 1),
            ks=float(np.max(tpr - fpr)),
            brier=float(brier_score_loss(y, p)),
            logloss=float(log_loss(y, p)),
            # Calibration-in-the-large: predicted / observed default rate.
            pred_obs_ratio=float(np.mean(p) / max(y.mean(), 1e-9)),
        )

    @staticmethod
    def roc_points(y, p, n_points=200):
        fpr, tpr, _ = roc_curve(y, p)
        step = max(len(fpr) // n_points, 1)
        return fpr[::step], tpr[::step]

    @staticmethod
    def band_table(y, p, n_bands=10):
        """Score deciles: observed vs predicted default rate per band."""
        df = pd.DataFrame({"y": np.asarray(y), "p": p})
        df["band"] = pd.qcut(df["p"].rank(method="first"), n_bands,
                             labels=range(1, n_bands + 1))
        g = df.groupby("band", observed=True).agg(
            n=("y", "size"), mean_pd=("p", "mean"), obs_rate=("y", "mean"),
            min_pd=("p", "min"), max_pd=("p", "max"))
        return g.reset_index()

    @staticmethod
    def psi(p_ref, p_new, n_bins=10):
        """Population stability index of the score distribution."""
        qs = np.quantile(p_ref, np.linspace(0, 1, n_bins + 1))
        qs[0], qs[-1] = -np.inf, np.inf
        ref = np.histogram(p_ref, qs)[0] / len(p_ref)
        new = np.histogram(p_new, qs)[0] / len(p_new)
        ref, new = np.clip(ref, 1e-6, None), np.clip(new, 1e-6, None)
        return float(np.sum((new - ref) * np.log(new / ref)))

    @staticmethod
    def by_group(df, y, p, group):
        """Observed vs predicted default rate by a grouping column."""
        g = pd.DataFrame({"grp": df[group].values, "y": np.asarray(y),
                          "p": p}).groupby("grp")
        return g.agg(n=("y", "size"), obs_rate=("y", "mean"),
                     mean_pd=("p", "mean")).reset_index()
