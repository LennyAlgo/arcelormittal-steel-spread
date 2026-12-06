"""Fetch the raw series from LSEG Workspace (Refinitiv), convert to EUR, align and cache.

Requires a running LSEG Workspace desktop session and `pip install refinitiv-data`.
Everything downstream (the notebook, the tests) reads the cached parquet files
in data/, so the analysis can be re-run without a data session.

Usage:
    python build_dataset.py                      # iron ore fetched as TIOc1 (USD -> EUR)
    python build_dataset.py --ore-csv path.csv   # iron ore from a Workspace CSV export
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import data_loader as dl  # noqa: E402
import steel_spread as ss  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="2020-01-02")
    ap.add_argument("--end", default="2025-10-13")
    ap.add_argument("--ore-csv", default=None,
                    help="Optional Workspace CSV export of iron ore (semicolon / decimal comma).")
    ap.add_argument("--ore-csv-usd", action="store_true",
                    help="Set if the CSV is in USD; by default it is assumed already converted to EUR.")
    args = ap.parse_args()

    raw = dl.load_all(start=args.start, end=args.end, ore_csv=args.ore_csv,
                      ore_csv_already_eur=not args.ore_csv_usd)
    cols = dl.to_eur_panel(raw)

    # Forward-fill onto the union of exchange calendars (max 5 days stale) rather
    # than inner-joining, which would drop every day any one market was closed.
    panel = ss.align_panel(cols, how="ffill", max_staleness=5)

    out = ROOT / "data" / "panel_daily.parquet"
    out.parent.mkdir(exist_ok=True)
    panel.to_parquet(out)
    print(f"\n{len(panel)} rows, {panel.index.min():%Y-%m-%d} -> {panel.index.max():%Y-%m-%d}")
    print(ss.data_quality_report(panel).to_string())
    print(f"\nCached -> {out}")


if __name__ == "__main__":
    main()
