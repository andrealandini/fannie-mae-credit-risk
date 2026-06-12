"""Shared helpers: head-sampling of raw files and type-aware parsing."""

import io

import numpy as np
import pandas as pd

import schema

NUMERIC_COLS = [f["short"] for f in schema.FIELDS if f["dtype"] in ("int", "float")]
DATE_COLS = [f["short"] for f in schema.FIELDS if f["dtype"] == "date_mmyyyy"]


def read_head_sample(path, sample_bytes):
    """Read the first `sample_bytes` of a raw quarterly file as a DataFrame.

    All 113 columns are returned as nullable strings (empty -> <NA>). The last
    (possibly truncated) line and the last loan_id (possibly truncated history)
    are dropped, so every loan in the result carries its complete monthly
    history within the file.
    """
    with open(path, "rb") as fh:
        raw = fh.read(sample_bytes)
    raw = raw[: raw.rfind(b"\n")]
    df = pd.read_csv(
        io.BytesIO(raw),
        sep="|",
        header=None,
        names=schema.COLUMNS,
        dtype="str",
        na_values=[""],
        keep_default_na=False,
        engine="c",
    )
    if len(df):
        df = df[df["loan_id"] != df["loan_id"].iloc[-1]]
    return df


def to_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def parse_mmyyyy(s):
    """MMYYYY string -> integer YYYYMM (vectorised); <NA> stays NaN."""
    v = pd.to_numeric(s, errors="coerce")
    return (v % 10000) * 100 + v // 10000


def dlq_bucket(s):
    """Map Current Loan Delinquency Status to a coarse bucket label."""
    v = pd.to_numeric(s, errors="coerce")
    return pd.cut(
        v,
        bins=[-0.5, 0.5, 1.5, 2.5, 5.5, np.inf],
        labels=["current", "30-59d", "60-89d", "90-179d", "180d+"],
    ).astype("str").where(v.notna(), s.where(s.isna(), "unknown"))
