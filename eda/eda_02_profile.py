"""Stage 2 — field profiling + loan-level extraction (the heavy stage).

Reads the first SAMPLE_BYTES of every quarterly file (complete loan histories,
see config.py for why this is an unbiased sample) and produces:

  output/field_profile.csv       per-column stats across all 113 fields
  output/value_counts.json       pooled value distributions of categorical fields
  output/loans.parquet           pooled loan-level table (1 row per sampled loan)
  output/panel_dlq_by_age.csv    loan_age x delinquency-bucket counts
  output/panel_dlq_by_period.csv reporting period x delinquency-bucket counts
  output/profile_meta.json       sampling stats, quality checks, loan estimates

Usage: python eda_02_profile.py [--mb 64] [--limit N]
"""

import argparse
import json
import time
from collections import Counter

import numpy as np
import pandas as pd

import common
import config
import schema

# Categorical fields worth a pooled value distribution (bounded cardinality).
SKIP_COUNTS = {"loan_id", "payment_history"}
COUNT_COLS = [f["short"] for f in schema.FIELDS
              if f["dtype"] == "str" and f["short"] not in SKIP_COUNTS]

DISTINCT_CAP = 20_000

# Loan-level extraction: static fields from the first observation ...
FIRST_COLS = [
    "loan_id", "channel", "seller_name", "orig_rate", "orig_upb", "orig_term",
    "orig_date", "first_payment_date", "oltv", "ocltv", "num_borrowers", "dti",
    "borrower_credit_score", "coborrower_credit_score", "first_time_buyer",
    "loan_purpose", "property_type", "num_units", "occupancy", "state", "msa",
    "zip3", "mi_pct", "mi_type", "amort_type", "io_indicator",
    "high_balance_flag", "special_program",
]
# ... dynamic/terminal fields from the last observation.
LAST_COLS = [
    "loan_id", "report_period", "loan_age", "curr_rate", "curr_upb",
    "dlq_status", "mod_flag", "zb_code", "zb_date", "upb_at_removal",
    "foreclosure_date", "disposition_date", "foreclosure_costs",
    "preservation_costs", "asset_recovery_costs", "misc_holding_costs",
    "holding_taxes", "net_sales_proceeds", "credit_enhancement_proceeds",
    "other_foreclosure_proceeds", "foreclosure_writeoff",
    "borrower_assistance_plan",
]
LAST_RENAME = {
    "report_period": "last_period", "loan_age": "last_age",
    "curr_rate": "last_rate", "curr_upb": "last_upb",
    "dlq_status": "last_dlq",
}

LOAN_NUMERIC = [
    "orig_rate", "orig_upb", "orig_term", "oltv", "ocltv", "num_borrowers",
    "dti", "borrower_credit_score", "coborrower_credit_score", "num_units",
    "mi_pct", "last_age", "last_rate", "last_upb", "upb_at_removal",
    "foreclosure_costs", "preservation_costs", "asset_recovery_costs",
    "misc_holding_costs", "holding_taxes", "net_sales_proceeds",
    "credit_enhancement_proceeds", "other_foreclosure_proceeds",
    "foreclosure_writeoff",
]

ZB_OUTCOME = {
    "01": "prepaid",
    "02": "credit_event", "03": "credit_event", "09": "credit_event",
    "15": "credit_event", "97": "credit_event", "98": "credit_event",
    "06": "repurchased", "16": "reperforming_sale", "96": "removed",
}


def new_agg():
    return dict(
        rows=0,
        missing=Counter(),
        parse_fail=Counter(),
        num=({}),       # col -> [count, sum, sumsq, min, max]
        date_minmax={},  # col -> [min, max] as YYYYMM
        distinct={c: set() for c in schema.COLUMNS},
        counts={c: Counter() for c in COUNT_COLS},
        example={},
    )


def update_profile(agg, df):
    agg["rows"] += len(df)
    agg["missing"].update(df.isna().sum().to_dict())
    for c in schema.COLUMNS:
        s = agg["distinct"][c]
        if s is not None:
            s.update(df[c].dropna().unique())
            if len(s) > DISTINCT_CAP:
                agg["distinct"][c] = None  # cardinality beyond cap
        if c not in agg["example"]:
            nn = df[c].dropna()
            if len(nn):
                agg["example"][c] = str(nn.iloc[0])
    for c in COUNT_COLS:
        agg["counts"][c].update(df[c].dropna().value_counts().to_dict())
    for c in common.NUMERIC_COLS:
        v = common.to_numeric(df[c])
        agg["parse_fail"][c] += int((df[c].notna() & v.isna()).sum())
        v = v.dropna()
        if len(v):
            st = agg["num"].setdefault(c, [0, 0.0, 0.0, np.inf, -np.inf])
            st[0] += len(v)
            st[1] += float(v.sum())
            st[2] += float((v.astype("float64") ** 2).sum())
            st[3] = min(st[3], float(v.min()))
            st[4] = max(st[4], float(v.max()))
    for c in common.DATE_COLS:
        v = common.parse_mmyyyy(df[c]).dropna()
        if len(v):
            mm = agg["date_minmax"].setdefault(c, [np.inf, -np.inf])
            mm[0] = min(mm[0], int(v.min()))
            mm[1] = max(mm[1], int(v.max()))


def extract_loans(df, vintage):
    first = df.drop_duplicates("loan_id", keep="first")[FIRST_COLS]
    last = (df.drop_duplicates("loan_id", keep="last")[LAST_COLS]
            .rename(columns=LAST_RENAME))
    g = df.groupby("loan_id", sort=False)
    dlq_num = common.to_numeric(df["dlq_status"])
    extra = pd.DataFrame({
        "n_obs": g.size(),
        "max_dlq": dlq_num.groupby(df["loan_id"], sort=False).max(),
    })
    loans = first.merge(last, on="loan_id").merge(extra, on="loan_id")
    loans.insert(1, "vintage", vintage)
    return loans


def finalize_loans(loans):
    for c in LOAN_NUMERIC + ["max_dlq"]:
        loans[c] = common.to_numeric(loans[c])
    for c in ("orig_date", "first_payment_date", "last_period", "zb_date",
              "foreclosure_date", "disposition_date"):
        loans[c] = common.parse_mmyyyy(loans[c]).astype("Int64")
    loans["outcome"] = (loans["zb_code"].map(ZB_OUTCOME)
                        .fillna("active").astype("category"))
    loans["ever_d90"] = loans["max_dlq"] >= 3
    loans["ever_d180"] = loans["max_dlq"] >= 6
    # Guide §2.1 recommended default definition: D180 OR credit-event ZB code.
    loans["default_flag"] = loans["ever_d180"] | (loans["outcome"] == "credit_event")
    loans["vintage_year"] = loans["vintage"].str[:4].astype(int)
    return loans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=config.SAMPLE_BYTES // 2**20)
    ap.add_argument("--limit", type=int, default=None, help="only first N files (testing)")
    args = ap.parse_args()
    sample_bytes = args.mb * 2**20

    files = config.quarter_files()[: args.limit]
    agg = new_agg()
    loan_frames = []
    dlq_age, dlq_period = Counter(), Counter()
    upb_zero_young = upb_young = 0  # privacy masking check (glossary field 12)
    t0 = time.time()

    for path in files:
        t = time.time()
        df = common.read_head_sample(path, sample_bytes)
        update_profile(agg, df)
        loan_frames.append(extract_loans(df, path.stem))

        bucket = common.dlq_bucket(df["dlq_status"])
        age = common.to_numeric(df["loan_age"])
        period = common.parse_mmyyyy(df["report_period"])
        vyear = int(path.stem[:4])
        dlq_age.update(zip([vyear] * len(df), age, bucket))
        dlq_period.update(zip(period, bucket))
        young = age <= 5
        upb_young += int(young.sum())
        upb_zero_young += int((young & (common.to_numeric(df["curr_upb"]) == 0)).sum())

        print(f"{path.stem}: {len(df):>9,} rows  {df['loan_id'].nunique():>7,} loans"
              f"  [{time.time()-t:5.1f}s]")

    loans = finalize_loans(pd.concat(loan_frames, ignore_index=True))
    loans.to_parquet(config.OUTPUT_DIR / "loans.parquet", index=False)

    # ---- field profile table -------------------------------------------------
    rows_total = agg["rows"]
    prof = []
    for f in schema.FIELDS:
        c = f["short"]
        miss = agg["missing"].get(c, 0)
        st = agg["num"].get(c)
        n_distinct = (len(agg["distinct"][c])
                      if agg["distinct"][c] is not None else None)
        mean = std = None
        if st and st[0]:
            mean = st[1] / st[0]
            var = max(st[2] / st[0] - mean**2, 0.0)
            std = var**0.5
        dmm = agg["date_minmax"].get(c)
        prof.append(dict(
            pos=f["pos"], column=c, name=f["name"], dtype=f["dtype"],
            in_sf=f["in_sf"],
            missing_pct=100 * miss / rows_total,
            n_distinct=n_distinct if n_distinct is not None else f">{DISTINCT_CAP}",
            parse_fail=agg["parse_fail"].get(c, 0),
            min=(st[3] if st else (dmm[0] if dmm else None)),
            mean=mean, std=std,
            max=(st[4] if st else (dmm[1] if dmm else None)),
            example=agg["example"].get(c, ""),
        ))
    pd.DataFrame(prof).to_csv(config.OUTPUT_DIR / "field_profile.csv", index=False)

    with open(config.OUTPUT_DIR / "value_counts.json", "w") as fh:
        json.dump({c: dict(cnt.most_common()) for c, cnt in agg["counts"].items()},
                  fh, indent=1)

    def counter_to_df(cnt, keys):
        d = pd.DataFrame([(*k, v) for k, v in cnt.items() if pd.notna(k[-2])],
                         columns=keys + ["dlq_bucket", "rows"])
        return d.sort_values(keys + ["dlq_bucket"])

    counter_to_df(dlq_age, ["vintage_year", "loan_age"]).to_csv(
        config.OUTPUT_DIR / "panel_dlq_by_age.csv", index=False)
    counter_to_df(dlq_period, ["report_period"]).to_csv(
        config.OUTPUT_DIR / "panel_dlq_by_period.csv", index=False)

    # ---- meta + estimated dataset totals ------------------------------------
    inv = pd.read_csv(config.OUTPUT_DIR / "inventory.csv").set_index("quarter")
    per_file = loans.groupby("vintage", observed=True).agg(
        loans_sampled=("loan_id", "size"), rows_per_loan=("n_obs", "mean"))
    per_file["est_loans_m"] = (inv["est_rows_m"].reindex(per_file.index)
                               / per_file["rows_per_loan"])
    per_file.to_csv(config.OUTPUT_DIR / "loans_per_file.csv")

    meta = dict(
        sample_mb_per_file=args.mb,
        n_files=len(files),
        rows_sampled=rows_total,
        loans_sampled=len(loans),
        sample_share_pct=round(100 * rows_total / (inv["est_rows_m"].sum() * 1e6), 2),
        est_total_loans_m=round(per_file["est_loans_m"].sum(), 1),
        mean_obs_per_loan=round(loans["n_obs"].mean(), 1),
        quality_checks=dict(
            non_sf_fields_all_empty=bool(all(
                agg["missing"].get(c, 0) == rows_total
                for c in schema.NON_SF_COLUMNS)),
            numeric_parse_failures=int(sum(agg["parse_fail"].values())),
            curr_upb_zero_share_age_le5=round(upb_zero_young / max(upb_young, 1), 4),
            dup_loan_period=int(loans.duplicated(["loan_id", "vintage"]).sum()),
        ),
        outcome_shares_pct={k: round(100 * v, 2) for k, v in
                            loans["outcome"].value_counts(normalize=True).items()},
        runtime_s=round(time.time() - t0, 1),
    )
    with open(config.OUTPUT_DIR / "profile_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
