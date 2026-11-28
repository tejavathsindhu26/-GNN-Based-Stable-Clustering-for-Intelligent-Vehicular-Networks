#!/usr/bin/env python3
"""Stage 1a - dataset collection.

Downloads the VANET highway mobility dataset used by the base paper (I-880, SUMO + NS-3) and
extracts the mobility file to data/mobility.tcl. If you have no internet, download the zip by hand
from the URL printed below, put it in data/raw/ and run again.

    python scripts/collect_dataset.py              # download + extract
    python scripts/collect_dataset.py --zip path/to/Mobility_Routing.zip
    python scripts/collect_dataset.py --synthetic  # no download: generate the simulated highway trace instead
"""
import argparse
import glob
import os
import shutil
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URLS = ["https://github.com/akhtarnabeel/VANETS_Mobility_Dataset/raw/main/Highway/MOBILITY/Highway_I880-S_California/Density_1/Mobility_Routing.zip",
        "https://raw.githubusercontent.com/akhtarnabeel/VANETS_Mobility_Dataset/main/Highway/MOBILITY/Highway_I880-S_California/Density_1/Mobility_Routing.zip"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", help="use an already downloaded zip")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="data/mobility.tcl")
    a = ap.parse_args()
    os.makedirs("data/raw", exist_ok=True)
    if a.synthetic:
        from src.mobility import generate_synthetic_tcl
        generate_synthetic_tcl(a.out.replace("mobility.tcl", "mobility_synthetic.tcl"))
        print("Synthetic trace written to", a.out.replace("mobility.tcl", "mobility_synthetic.tcl"))
        return
    zp = a.zip or "data/raw/Mobility_Routing.zip"
    if not os.path.exists(zp):
        for u in URLS:
            try:
                print("Downloading", u)
                urllib.request.urlretrieve(u, zp)
                break
            except Exception as e:
                print("  failed:", e)
        else:
            sys.exit("Download failed (no internet?). Get the zip from\n  " + URLS[0] + "\nput it in data/raw/ and re-run.")
    with zipfile.ZipFile(zp) as z:
        z.extractall("data/raw/extracted")
    cands = [f for f in glob.glob("data/raw/extracted/**/*", recursive=True)
             if os.path.isfile(f) and f.lower().endswith((".tcl", ".csv", ".txt", ".tr"))]
    cands.sort(key=lambda f: ("mobility" not in os.path.basename(f).lower(), -os.path.getsize(f)))
    if not cands:
        sys.exit("No mobility file found in the zip; look inside data/raw/extracted manually.")
    shutil.copy(cands[0], a.out if cands[0].lower().endswith(".tcl") else a.out.replace(".tcl", os.path.splitext(cands[0])[1]))
    print("Mobility file:", cands[0], "->", a.out, "\nNext: python scripts/prepare_data.py --raw", a.out)


if __name__ == "__main__":
    main()
