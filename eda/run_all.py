"""Run the full EDA pipeline end to end.

  python run_all.py            # default 64 MB sample per quarterly file
  python run_all.py --mb 128   # larger sample

Stages:
  build_schema.py          glossary xlsx -> schema.py (113-field layout)
  eda_01_inventory.py      head/tail census of all quarterly files (~1 min)
  eda_02_profile.py        head-sample profiling + loan extraction (~20 min @ 64 MB)
  eda_03_report_assets.py  tables, figures, prose macros for the report (~1 min)

The report (report/eda_report.tex) \\input{}s everything from output/.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)} ===")
    subprocess.run([sys.executable, str(HERE / script), *args], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=64,
                    help="MB sampled from the head of each quarterly file")
    args = ap.parse_args()

    run("build_schema.py")
    run("eda_01_inventory.py")
    run("eda_02_profile.py", "--mb", str(args.mb))
    run("eda_03_report_assets.py")
    print("\nDone. Compile report/eda_report.tex (from the report/ directory).")
