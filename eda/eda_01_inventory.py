"""Stage 1 — file inventory.

Reads only the head and tail (~1 MB each) of every quarterly file, so it runs
in about a minute on the full 871 GB dataset. Produces:

  output/inventory.csv      one row per quarterly file
  output/inventory_meta.json  dataset-level totals

Per file: size, field-count check, mean line length, estimated row count,
first/last monthly reporting period observed.
"""

import json
import time
from pathlib import Path

import pandas as pd

import config

CHUNK = 1024 * 1024  # 1 MB from each end


def lines_from(path: Path, where: str):
    size = path.stat().st_size
    with open(path, "rb") as fh:
        if where == "tail":
            fh.seek(max(size - CHUNK, 0))
        raw = fh.read(CHUNK)
    lines = raw.split(b"\n")
    # Drop the partial line at the cut boundary.
    return lines[:-1] if where == "head" else lines[1:]


def main():
    t0 = time.time()
    records = []
    for path in config.quarter_files():
        size = path.stat().st_size
        head = [l for l in lines_from(path, "head") if l]
        tail = [l for l in lines_from(path, "tail") if l]
        fields = {l.count(b"|") + 1 for l in head + tail}
        periods = [l.split(b"|")[2].decode() for l in head + tail]
        # MMYYYY -> YYYYMM for ordering
        periods = sorted(p[2:] + p[:2] for p in periods if len(p) == 6)
        mean_len = sum(map(len, head)) / len(head) + 1  # +1 newline
        records.append(
            dict(
                quarter=path.stem,
                size_gb=size / 1e9,
                n_fields=fields.pop() if len(fields) == 1 else f"MIXED{fields}",
                mean_line_bytes=round(mean_len, 1),
                est_rows_m=size / mean_len / 1e6,
                first_period=periods[0],
                last_period=periods[-1],
            )
        )
        print(f"{path.stem}: {size/1e9:6.2f} GB  ~{size/mean_len/1e6:6.1f} M rows  "
              f"{periods[0]}..{periods[-1]}")

    inv = pd.DataFrame(records)
    inv.to_csv(config.OUTPUT_DIR / "inventory.csv", index=False)

    meta = dict(
        n_files=len(inv),
        total_gb=round(inv.size_gb.sum(), 1),
        est_total_rows_m=round(inv.est_rows_m.sum(), 1),
        n_fields=sorted(inv.n_fields.unique().tolist()),
        first_vintage=inv.quarter.min(),
        last_vintage=inv.quarter.max(),
        first_period=inv.first_period.min(),
        last_period=inv.last_period.max(),
        runtime_s=round(time.time() - t0, 1),
    )
    with open(config.OUTPUT_DIR / "inventory_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
