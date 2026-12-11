#!/usr/bin/env python3
"""
process_timeseries.py

Pre-processing tool to optimize timeseries CSV files for the land ice web portal.
Takes the aggregate basin CSVs and their uncertainty CSVs and splits them into
individual JSON files per basin (e.g., basin_1.json, basin_AIS.json) for O(1)
loading in the browser.

Only the products whose inputs are given are processed:

    dH:  --dh <height change CSV>  --dh_unc <height change uncertainty CSV>
         writes basin_<id>.json
    dM:  --dm <mass change CSV>    --dm_unc <mass change uncertainty CSV>
         writes basin_dm_<id>.json

(--unc is accepted as an alias of --dh_unc.) Uncertainties are matched to the
data by the 'time' column, not by row, so the two files must come from the
same processing run: data epochs with no matching uncertainty are an error.
"""

import argparse
import json
import os
import sys

import pandas as pd

# Mapping of Rignot 2016 basin strings (as seen in the CSV) to their integer index.
# Aggregate basins are kept as their string representation.
BASIN_MAPPING = {
    "H-Hp": 1,
    "F-G": 2,
    "E-Ep": 3,
    "D-Dp": 4,
    "Cp-D": 5,
    "B-C": 6,
    "A-Ap": 7,
    "Jpp-K": 8,
    "G-H": 9,
    "Dp-E": 10,
    "Ap-B": 11,
    "C-Cp": 12,
    "K-A": 13,
    "J-Jpp": 14,
    "Ipp-J": 15,
    "I-Ipp": 16,
    "Hp-I": 17,
    "Ep-F": 18,
    # Aggregates
    "AIS": "AIS",
    "WAIS": "WAIS",
    "EAIS": "EAIS",
    "APIS": "APIS",
}

# Decimal places used to match epochs between a data CSV and its uncertainty
# CSV, so float formatting differences between the two files do not matter
TIME_MATCH_DECIMALS = 6

# Per product: label, column suffixes in the data / uncertainty CSVs, the JSON
# key for the value, and the output file name prefix
PRODUCTS = {
    "dh": {
        "label": "DH",
        "data_suffix": "_height_change",
        "unc_suffix": "_dh_uncertainty",
        "value_key": "dh",
        "out_prefix": "basin_",
    },
    "dm": {
        "label": "DM",
        "data_suffix": "_mass_change_Gt",
        "unc_suffix": "_uncertainty_Gt",
        "value_key": "dm",
        "out_prefix": "basin_dm_",
    },
}


def to_json_value(val):
    """Return val as a JSON-serialisable float, or None if it is missing."""
    return None if pd.isna(val) else float(val)


def process_product(product, data_csv, unc_csv, outdir):
    """Split one product's data and uncertainty CSVs into per-basin JSON files.

    Args:
        product (str): 'dh' or 'dm', a key of PRODUCTS
        data_csv (str): path of the data CSV
        unc_csv (str): path of the matching uncertainty CSV
        outdir (str): directory to write the JSON files to

    Returns:
        bool: True if every basin was written, False otherwise
    """
    cfg = PRODUCTS[product]
    label = cfg["label"]

    print(f"\nReading {label} CSV: {data_csv}")
    df_data = pd.read_csv(data_csv)
    print(f"Reading {label} Uncertainty CSV: {unc_csv}")
    df_unc = pd.read_csv(unc_csv)

    for name, df in ((data_csv, df_data), (unc_csv, df_unc)):
        if "time" not in df.columns:
            print(f"Error: 'time' column missing from {name}")
            return False

    # Line the uncertainties up with the data epochs by time
    df_data["_time_key"] = df_data["time"].round(TIME_MATCH_DECIMALS)
    df_unc["_time_key"] = df_unc["time"].round(TIME_MATCH_DECIMALS)
    if df_unc["_time_key"].duplicated().any():
        print(f"Error: duplicate times in {unc_csv}")
        return False

    unmatched = ~df_data["_time_key"].isin(df_unc["_time_key"])
    if unmatched.any():
        print(
            f"Error: {unmatched.sum()} of {len(df_data)} {label} epochs have no "
            f"uncertainty in {unc_csv} (data covers {df_data['time'].min()} to "
            f"{df_data['time'].max()}, uncertainty covers {df_unc['time'].min()} to "
            f"{df_unc['time'].max()}). Are the two files from the same run?"
        )
        return False

    data_cols = [c for c in df_data.columns if c.endswith(cfg["data_suffix"])]
    unc_cols = [c for c in df_unc.columns if c.endswith(cfg["unc_suffix"])]
    df = df_data[["time", "_time_key"] + data_cols].merge(
        df_unc[["_time_key"] + unc_cols], on="_time_key", how="left"
    )

    generated = 0
    for basin_str, basin_idx in BASIN_MAPPING.items():
        data_col = f"{basin_str}{cfg['data_suffix']}"
        unc_col = f"{basin_str}{cfg['unc_suffix']}"

        if data_col not in df_data.columns or unc_col not in unc_cols:
            print(
                f"Warning: Missing data columns for {label} basin '{basin_str}'."
                f" Looked for '{data_col}' in {data_csv} and '{unc_col}' in {unc_csv}."
            )
            continue

        records = [
            {
                "time": float(row["time"]),
                cfg["value_key"]: to_json_value(row[data_col]),
                "uncertainty": to_json_value(row[unc_col]),
            }
            for _, row in df.iterrows()
        ]

        out_file = os.path.join(outdir, f"{cfg['out_prefix']}{basin_idx}.json")
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        print(f"Generated {out_file} (from {basin_str})")
        generated += 1

    print(
        f"Generated {generated} of {len(BASIN_MAPPING)} {label} JSON timeseries files, "
        f"covering {df_data['time'].min()} to {df_data['time'].max()}."
    )
    return generated == len(BASIN_MAPPING)


def main():
    """Main entry point for processing timeseries CSVs."""
    parser = argparse.ArgumentParser(
        description=(
            "Process and split timeseries CSVs for the land ice portal. "
            "Give --dh and --dh_unc to process dH, and/or --dm and --dm_unc to process dM."
        )
    )
    parser.add_argument("--dh", type=str, help="Path to the height change CSV file.")
    parser.add_argument(
        "--dh_unc",
        "--unc",
        dest="dh_unc",
        type=str,
        help="Path to the height change uncertainty CSV file (--unc is an alias).",
    )
    parser.add_argument("--dm", type=str, help="Path to the mass change CSV file.")
    parser.add_argument("--dm_unc", type=str, help="Path to the mass change uncertainty CSV file.")
    parser.add_argument(
        "--outdir",
        type=str,
        required=True,
        help="Output directory for the JSON files.",
    )

    args = parser.parse_args()

    jobs = []
    for product, data_csv, unc_csv in (
        ("dh", args.dh, args.dh_unc),
        ("dm", args.dm, args.dm_unc),
    ):
        if data_csv is None and unc_csv is None:
            continue
        if data_csv is None or unc_csv is None:
            unc_flag = "--dh_unc (or --unc)" if product == "dh" else "--dm_unc"
            parser.error(f"--{product} and {unc_flag} must be given together")
        for path in (data_csv, unc_csv):
            if not os.path.isfile(path):
                parser.error(f"file not found: {path}")
        jobs.append((product, data_csv, unc_csv))

    if not jobs:
        parser.error("nothing to do: give --dh and --dh_unc, and/or --dm and --dm_unc")

    os.makedirs(args.outdir, exist_ok=True)

    ok = True
    for product, data_csv, unc_csv in jobs:
        ok = process_product(product, data_csv, unc_csv, args.outdir) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
