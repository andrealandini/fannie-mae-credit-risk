"""Shared configuration for the EDA pipeline."""

from pathlib import Path

# Raw quarterly acquisition files (pipe-delimited, no header, 113 fields).
DATA_DIR = Path("/mnt/e/fannie-mae")

# Repository folders.
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

# The full dataset is ~871 GB on a slow external drive (~30 MB/s), so a full
# scan is not practical (~8 h of pure I/O). Each quarterly file is sorted by
# loan_id (loan ids are effectively random), so reading the head of every file
# yields an unbiased sample of complete loan histories for that acquisition
# vintage. SAMPLE_BYTES controls how much of each file is read.
SAMPLE_BYTES = 64 * 1024 * 1024  # 64 MB per file ≈ 250-300k rows

for d in (OUTPUT_DIR, TABLES_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)


def quarter_files():
    """All quarterly files, sorted chronologically (e.g. 2000Q1 ... 2025Q4)."""
    return sorted(DATA_DIR.glob("*.csv"), key=lambda p: p.stem)
