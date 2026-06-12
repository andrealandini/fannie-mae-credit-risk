"""PDDataset — modeling dataset construction for the PD models.

Target (cohort PD): default within the first HORIZON=60 months of loan life,
where default = first reaching 180+ days delinquent OR credit-event removal
(guide §2.1). Loans that prepay before defaulting are non-defaults (competing
risk, resolved against default within the window). Loans censored before the
horizon without an event (young actives) are excluded from the cohort sample;
they ARE retained by the hazard expansion, which censors them correctly.

Out-of-time design (split by acquisition vintage, never randomly):
  train       2000--2014   (two full cycles incl. the GFC)
  validation  2015--2017   (model selection, calibration)
  test        2018--2020   (final out-of-time assessment, incl. COVID)
Vintages after 2020 cannot have 60 months of history at the 2025-12 data cut
and are excluded entirely.
"""

import numpy as np
import pandas as pd

HORIZON = 60          # months
TRAIN_END = 2014      # vintage years
VAL_END = 2017
TEST_END = 2020

NUM_FEATURES = [
    "borrower_credit_score", "oltv", "cltv_gap", "dti", "orig_rate",
    "rate_spread", "log_upb", "orig_term", "num_borrowers", "mi_pct",
]
CAT_FEATURES = [
    "channel", "loan_purpose", "property_type", "occupancy",
    "first_time_buyer", "num_units_cat", "state",
]
FEATURES = NUM_FEATURES + CAT_FEATURES


class PDDataset:
    """Build, engineer and split the PD modeling table."""

    def __init__(self, parquet_path, horizon=HORIZON):
        self.horizon = horizon
        self.raw = pd.read_parquet(parquet_path)

    # ------------------------------------------------------------ features
    def engineer(self, df):
        df = df.copy()
        df["log_upb"] = np.log(df["orig_upb"])
        # Note-rate spread vs. the vintage-quarter average: separates
        # borrower-level pricing (risk) from the rate environment, which a
        # vintage-blind OOT model must not learn from the level alone.
        df["rate_spread"] = (df["orig_rate"]
                             - df.groupby("vintage")["orig_rate"].transform("mean"))
        df["mi_pct"] = df["mi_pct"].fillna(0.0)
        # CLTV and LTV are near-collinear (the logit splits their effect with
        # opposite signs); keep LTV plus the subordinate-financing gap.
        df["cltv_gap"] = (df["ocltv"] - df["oltv"]).clip(lower=0).fillna(0)
        df["num_units_cat"] = df["num_units"].astype("Int64").astype(str)
        for c in CAT_FEATURES:
            df[c] = df[c].fillna("missing").astype(str)
        return df

    # ------------------------------------------------------------- targets
    def build_cohort(self):
        """Loan-level table with the within-horizon default target."""
        df = self.engineer(self.raw)
        df = df[df.vintage_year <= TEST_END]

        h = self.horizon
        df["default_h"] = df["is_default"] & (df["default_age"] <= h)
        # Eligible: defaulted within horizon, or observed (or terminated
        # non-default) through the horizon. Excluded: loans censored before
        # the horizon with no event and no termination.
        observed_h = (df["event_age"] >= h).fillna(False)
        terminated = df["outcome"] != "active"
        df["eligible"] = df["default_h"] | observed_h | (
            terminated & ~df["is_default"])
        out = df[df.eligible].copy()
        out["target"] = out["default_h"].astype(int)
        return out

    @staticmethod
    def split(df):
        tr = df[df.vintage_year <= TRAIN_END]
        va = df[(df.vintage_year > TRAIN_END) & (df.vintage_year <= VAL_END)]
        te = df[(df.vintage_year > VAL_END) & (df.vintage_year <= TEST_END)]
        return tr, va, te

    # ----------------------------------------------------- hazard expansion
    def build_loan_years(self, max_years=10):
        """Person-period expansion: one row per loan per year of life.

        target = defaults during that year of life; loans exit the risk set
        on default, termination, or censoring. Static covariates repeat;
        `age_year` (1-based) carries the seasoning profile.
        """
        df = self.engineer(self.raw)
        df = df[df.vintage_year <= TEST_END].copy()

        end_age = df["default_age"].fillna(df["event_age"])
        df = df[end_age.notna()].copy()
        end_age = end_age.dropna()

        true_years = np.ceil(end_age.clip(lower=1) / 12).astype(int)
        years_alive = true_years.clip(1, max_years)
        # A default beyond the cap is censoring within the modeled window.
        event_in_window = df["is_default"].values & (
            true_years.values <= max_years)
        idx = np.repeat(df.index.values, years_alive.values)
        panel = df.loc[idx, FEATURES + ["loan_id"]].copy()
        age_year = np.concatenate([np.arange(1, n + 1) for n in years_alive])
        panel["age_year"] = age_year
        last_year = np.repeat(years_alive.values, years_alive.values)
        is_dflt = np.repeat(event_in_window, years_alive.values)
        panel["target"] = ((panel["age_year"].values == last_year) & is_dflt
                           ).astype(int)
        panel["vintage_year"] = np.repeat(df["vintage_year"].values,
                                          years_alive.values)
        return panel
