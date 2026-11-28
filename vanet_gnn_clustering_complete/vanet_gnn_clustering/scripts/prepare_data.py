#!/usr/bin/env python3
"""Stage 1b - preprocessing + validation. Writes a cleaned CSV and a validation report.

    python scripts/prepare_data.py --raw data/mobility_synthetic.tcl
    python scripts/prepare_data.py --raw data/mobility.tcl --out data/mobility_clean.csv
Then run the pipeline on the cleaned file:  python run.py --data data/mobility_clean.csv --warmup 0
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mobility import load_csv, parse_ns2_tcl
from src.preprocess import validate_and_clean


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/mobility_synthetic.tcl")
    ap.add_argument("--out", default="data/mobility_clean.csv")
    ap.add_argument("--report", default="results/dataset_report.json")
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--max-speed", type=float, default=70.0, help="m/s; larger implied jumps are removed")
    a = ap.parse_args()
    df = load_csv(a.raw) if a.raw.lower().endswith(".csv") else parse_ns2_tcl(a.raw, a.dt)
    clean, rep = validate_and_clean(df, max_speed=a.max_speed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    clean.rename(columns={"t": "time"}).to_csv(a.out, index=False)
    rep["source"] = os.path.basename(a.raw)
    json.dump(rep, open(a.report, "w"), indent=2)
    print(json.dumps(rep, indent=2))
    print(f"\nCleaned data -> {a.out}\nReport       -> {a.report}\nStatus       : {'PASSED' if rep['passed'] else 'CHECK THE DATA'}")


if __name__ == "__main__":
    main()
