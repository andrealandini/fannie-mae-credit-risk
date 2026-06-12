"""PD stage 1 — build the modeling loan table from the raw quarterly files.

Same unbiased head-sampling as the EDA (see eda/config.py), but in addition
to the static origination attributes and terminal outcome this extracts the
EVENT TIMING each PD target needs:

  d90_age   loan age (months) at first 90+ days delinquency
  d180_age  loan age at first 180+ days delinquency
  event_age loan age on the final observed row (termination or censoring)
  default_age  age at default = min(d180_age, event_age if credit-event ZB)

Output: output/pd/pd_loans.parquet  (one row per sampled loan)

Usage: python pd_01_build_dataset.py [--mb 64] [--limit N]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / "eda"))
import common                                            # noqa: E402
import config                                            # noqa: E402
from eda_02_profile import extract_loans, finalize_loans  # noqa: E402

PD_DIR = config.OUTPUT_DIR / "pd"
PD_DIR.mkdir(parents=True, exist_ok=True)


def first_age_at(df, cond):
    """Per loan: minimum loan_age among rows satisfying cond."""
    age = common.to_numeric(df["loan_age"])
    sub = age[cond]
    if not len(sub):
        return pd.Series(dtype="float64", name="loan_age")
    return sub.groupby(df["loan_id"][cond]).min()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    frames = []
    t0 = time.time()
    for path in config.quarter_files()[: args.limit]:
        t = time.time()
        df = common.read_head_sample(path, args.mb * 2**20)
        loans = extract_loans(df, path.stem)

        dlq = common.to_numeric(df["dlq_status"])
        ages = pd.DataFrame({
            "d90_age": first_age_at(df, dlq >= 3),
            "d180_age": first_age_at(df, dlq >= 6),
        })
        loans = loans.merge(ages, left_on="loan_id", right_index=True, how="left")
        frames.append(loans)
        print(f"{path.stem}: {len(loans):>7,} loans  [{time.time()-t:5.1f}s]")

    loans = finalize_loans(pd.concat(frames, ignore_index=True))

    # Event timing. loan_age is blank on the zero-balance (final) row of
    # terminated loans, so derive the final age from reporting periods:
    # loan_age == months(first_payment_date -> report_period) + 1 holds for
    # 99.99% of observed rows. last_period is the termination month for
    # closed loans and the data cut for active ones.
    lp, fp = loans["last_period"], loans["first_payment_date"]
    loans["event_age"] = ((lp // 100 - fp // 100) * 12
                          + (lp % 100 - fp % 100) + 1).astype("Float64")
    credit = loans["outcome"] == "credit_event"
    loans["default_age"] = loans["d180_age"]
    loans.loc[credit, "default_age"] = (
        loans.loc[credit, ["d180_age", "event_age"]].min(axis=1))
    loans["is_default"] = loans["default_age"].notna()

    out = PD_DIR / "pd_loans.parquet"
    loans.to_parquet(out, index=False)
    meta = dict(
        sample_mb_per_file=args.mb,
        loans=len(loans),
        defaults=int(loans["is_default"].sum()),
        default_rate_pct=round(100 * loans["is_default"].mean(), 3),
        runtime_s=round(time.time() - t0, 1),
    )
    (PD_DIR / "pd_loans_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
