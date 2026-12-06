"""Data loading for the steel-spread strategy.

Requires an LSEG Workspace (Refinitiv) licence and the `refinitiv-data` package.
Kept separate from `steel_spread.py` so the engine stays testable without a
data session. Nothing here is imported by the engine.

Instrument notes
----------------
HRC          EHRc1 is the front-month EU HRC future, quoted in EUR/tonne.
             Request the SETTLEMENT price, not TRDPRC_1: the EU HRC front month
             is illiquid and a last-traded feed repeats the same value for days
             (e.g. 580, 580, 580, 576, 581). A rolling standard deviation over a near-constant series
             collapses toward zero and makes any z-score threshold fire on the
             first real print.

Iron ore     TIOc1 is CME's Iron Ore 62% Fe CFR China (Platts) future, natively
             USD/dry metric tonne. NOTE: the CSV export in this project was
             already converted to EUR on download -- verified
             against the series' own extremes (max 186.23 on 2021-07-20, which
             is $219 at that day's EURUSD of 1.178, matching the all-time high
             of $219.77). Set `already_eur=True` for that file so it is not
             converted twice.

Coking coal  No single RIC is universal across licences, so `COAL_RIC_CANDIDATES`
             is tried in order and the first that returns data wins. All are
             USD/tonne and must be converted to EUR.

FX           EUR= is spot EURUSD (USD per 1 EUR). Converting the USD input legs
             to EUR is deliberate: ArcelorMittal buys ore and coal in USD but
             sells steel and reports in EUR, so a stronger dollar genuinely
             squeezes its margin. A EUR-converted input leg captures that.
"""

from __future__ import annotations

import pandas as pd

MT_RIC = "MT.AS"
HRC_RIC = "EHRc1"
ORE_RIC = "TIOc1"
FX_RIC = "EUR="

# Benchmarks for the hedged variant, in preference order.
BENCH_RIC_CANDIDATES = [
    ".SXPP",   # STOXX Europe 600 Basic Resources -- closest sector hedge
    ".STOXX",  # STOXX Europe 600 -- broad fallback
    ".AEX",    # Amsterdam, MT's listing venue
]

# Coking coal: premium low-vol HCC FOB Australia is the global benchmark that
# European coke prices track. Confirmed available on this licence:
#   SCAFc1  SGX TSI FOB Australia Premium Coking Coal future, USD/t,
#           full 2020-2025 coverage. This is the one to use.
#   DJMc1   Dalian coking coal, CNY/t. Chinese DOMESTIC market -- different
#           quality spec, subject to capital controls and Chinese policy, and
#           a poor proxy for what a European mill pays. Kept only as a last
#           resort, and it needs a CNY (not USD) conversion.
# The Platts physical assessments (PLVHA00, HCCAU00, TS01034) appear in search
# but return no history on this licence.
COAL_RIC_CANDIDATES = ["SCAFc1", "DJMc1"]

# Quote currency per RIC. Converting DJMc1 with EURUSD would be badly wrong --
# it is CNY-denominated and trades around 900, not 190.
CURRENCY_BY_RIC = {
    "SCAFc1": "USD",
    "DJMc1": "CNY",
    "TIOc1": "USD",
    "EHRc1": "EUR",
}

FX_RIC_BY_CURRENCY = {"USD": "EUR=", "CNY": "EURCNY="}

# Settlement first, last-trade only as a fallback.
PRICE_FIELDS = ["TR.SETTLEMENTPRICE", "TR.CLOSEPRICE", "SETTLE", "TRDPRC_1"]

MONTH_NL = {
    "jan": 1, "feb": 2, "mrt": 3, "apr": 4, "mei": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "okt": 10, "nov": 11, "dec": 12,
}


def open_session():
    """Open the Refinitiv desktop session. Requires Workspace to be running."""
    import refinitiv.data as rd

    rd.open_session()
    return rd


def read_nl_csv(path: str, value_name: str = "Close") -> pd.Series:
    """Read a Refinitiv CSV exported with Dutch locale settings.

      * Semicolon-separated with decimal commas ("92,09").
      * Dates like "13/okt/25" need the Dutch month names mapped explicitly;
        pandas cannot parse them under a non-Dutch locale.
    """
    raw = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    date_col = next(c for c in raw.columns if "date" in c.lower())
    val_col = value_name if value_name in raw.columns else raw.columns[1]

    def parse(s: str) -> pd.Timestamp:
        d, m, y = str(s).strip().lower().split("/")
        return pd.Timestamp(2000 + int(y), MONTH_NL[m[:3]], int(d))

    out = pd.Series(
        pd.to_numeric(raw[val_col], errors="coerce").values,
        index=raw[date_col].map(parse),
    ).sort_index()
    out = out[out.notna()]
    if out.empty:
        raise ValueError(f"{path} parsed to an empty series -- check the delimiter/decimal")
    return out.rename(val_col)


def fetch(rd, ric: str, start: str, end: str, fields: list[str] | None = None,
          interval: str = "daily") -> pd.Series | None:
    """Fetch one series, trying each field until one returns data.

    Returns None rather than raising so callers can fall back to another RIC.
    """
    for field in (fields or PRICE_FIELDS):
        try:
            df = rd.get_history(
                universe=ric, fields=[field], interval=interval, start=start, end=end
            )
        except Exception:
            continue
        if df is None or df.empty:
            continue
        s = df.iloc[:, 0]
        s = pd.to_numeric(s, errors="coerce").astype("float64").dropna()
        if s.empty:
            continue
        s.index = pd.to_datetime(s.index).normalize()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        print(f"    {ric:<10} via {field:<22} {len(s):>5} rows  "
              f"{s.index.min().date()} -> {s.index.max().date()}")
        return s.rename(ric)
    print(f"    {ric:<10} NO DATA (tried {fields or PRICE_FIELDS})")
    return None


def fetch_first(rd, rics: list[str], start: str, end: str, label: str,
                fields: list[str] | None = None) -> tuple[str, pd.Series] | tuple[None, None]:
    """Try each RIC in order, return the first that yields data."""
    print(f"  {label}:")
    for ric in rics:
        s = fetch(rd, ric, start, end, fields)
        if s is not None and len(s) > 50:
            return ric, s
    return None, None


def load_all(
    start: str = "2020-01-02",
    end: str = "2025-10-13",
    ore_csv: str | None = None,
    ore_csv_already_eur: bool = True,
) -> dict:
    """Fetch everything needed for the strategy and return raw (unaligned) series.

    Alignment is left to `steel_spread.align_panel` so the calendar handling is
    visible and testable rather than buried in the loader.
    """
    rd = open_session()
    out: dict = {"start": start, "end": end, "rics": {}}

    print("Fetching:")
    print("  Equity:")
    mt = fetch(rd, MT_RIC, start, end, ["TR.CLOSEPRICE(Adjusted=1)", "TR.PriceClose"])
    if mt is None:
        raise RuntimeError("Could not fetch MT.AS")
    out["MT"] = mt
    # Adjusted=1 matters for dividends. The 1-for-3 reverse split was May 2017,
    # before this sample, so it is not a concern for a 2020 start.

    bench_ric, bench = fetch_first(rd, BENCH_RIC_CANDIDATES, start, end, "Benchmark")
    out["BENCH"] = bench
    out["rics"]["bench"] = bench_ric

    print("  FX:")
    fx = fetch(rd, FX_RIC, start, end, ["TR.CLOSEPRICE", "TRDPRC_1", "MID_PRICE"])
    if fx is None:
        raise RuntimeError("Could not fetch EURUSD (EUR=); needed to convert USD legs")
    out["EURUSD"] = fx

    print("  HRC:")
    hrc = fetch(rd, HRC_RIC, start, end)
    out["HRC_EUR"] = hrc  # already EUR/tonne

    print("  Iron ore:")
    if ore_csv:
        ore = read_nl_csv(ore_csv)
        print(f"    from CSV {len(ore)} rows  {ore.index.min().date()} -> {ore.index.max().date()}"
              f"  ({'EUR already' if ore_csv_already_eur else 'USD, will convert'})")
        out["IronOre_EUR"] = ore if ore_csv_already_eur else None
        out["IronOre_USD"] = None if ore_csv_already_eur else ore
    else:
        ore = fetch(rd, ORE_RIC, start, end)
        out["IronOre_USD"] = ore  # native USD from Refinitiv

    coal_ric, coal = fetch_first(rd, COAL_RIC_CANDIDATES, start, end, "Coking coal")
    out["CokingCoal"] = coal
    out["rics"]["coal"] = coal_ric
    out["coal_ccy"] = CURRENCY_BY_RIC.get(coal_ric, "USD")
    if coal_ric == "DJMc1":
        print("\n  !! Falling back to Dalian coking coal (CNY, Chinese domestic).")
        print("     This is a weak proxy for a European mill's coal cost.")
    if coal is not None and out["coal_ccy"] == "CNY":
        print("  FX (CNY):")
        out["EURCNY"] = fetch(rd, "EURCNY=", start, end,
                              ["TR.CLOSEPRICE", "MID_PRICE", "TRDPRC_1"])
    if coal is None:
        print("\n  !! No coking coal series found. Falling back to the ore-only")
        print("     spread (build_spread(..., coal=None)), which misses the most")
        print("     volatile input. Search Refinitiv for a PLV HCC FOB Australia")
        print("     RIC your licence permits and add it to COAL_RIC_CANDIDATES.")

    return out


def to_eur_panel(raw: dict) -> pd.DataFrame:
    """Convert USD legs to EUR and return the unaligned EUR-denominated frame.

    Keeps the USD series alongside so the FX contribution to each leg can be
    inspected separately -- useful because the EUR ore leg's returns are
    commodity returns PLUS FX returns, while the HRC leg is natively EUR and
    contains no FX at all.
    """
    from steel_spread import convert_to_eur

    fx = raw["EURUSD"]
    cols: dict[str, pd.Series] = {}

    if raw.get("HRC_EUR") is not None:
        cols["HRC_EUR"] = raw["HRC_EUR"].rename("HRC_EUR")

    if raw.get("IronOre_EUR") is not None:
        cols["IronOre_EUR"] = raw["IronOre_EUR"].rename("IronOre_EUR")
    elif raw.get("IronOre_USD") is not None:
        cols["IronOre_EUR"] = convert_to_eur(raw["IronOre_USD"], fx).rename("IronOre_EUR")

    if raw.get("CokingCoal") is not None:
        ccy = raw.get("coal_ccy", "USD")
        # EURCNY= is CNY per 1 EUR, same quoting direction as EUR=, so the
        # same divide applies -- but with the right rate.
        coal_fx = fx if ccy == "USD" else raw["EURCNY"]
        cols["CokingCoal_EUR"] = convert_to_eur(raw["CokingCoal"], coal_fx).rename("CokingCoal_EUR")

    cols["MT"] = raw["MT"].rename("MT")
    if raw.get("BENCH") is not None:
        cols["BENCH"] = raw["BENCH"].rename("BENCH")
    cols["EURUSD"] = fx.rename("EURUSD")
    return cols


if __name__ == "__main__":
    # Smoke test: fetch everything from Workspace. See build_dataset.py for the full pipeline.
    raw = load_all()
    print("\nFetched:", {k: (len(v) if isinstance(v, pd.Series) else v)
                         for k, v in raw.items() if not isinstance(v, (str, dict))})
