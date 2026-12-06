# Data

The raw price series are licensed from LSEG Workspace (Refinitiv) and are **not included** in this
repository. The notebook is committed with its outputs, so every table and chart can be read without
the data.

To re-run the analysis you need two files in this folder:

| File | Contents | Built by |
|---|---|---|
| `panel_daily.parquet` | Daily, 2020–2025: `MT`, `BENCH` (.SXPP), `HRC_EUR` (EHRc1 settlement), `IronOre_EUR` (TIOc1), `CokingCoal_EUR` (SCAFc1), `EURUSD` | `python build_dataset.py` |
| `long_daily.parquet` | Daily, 2008–2025: `HRC_US_USD` (HRCc1), `HRC_EU_EUR` (EHRc1), `EURUSD`, `BENCH`, and closes for ArcelorMittal, Salzgitter, Thyssenkrupp, SSAB, Voestalpine, Aperam, Acerinox, Outokumpu | Same RICs via `src/data_loader.fetch` |

All commodity legs are in EUR per tonne. USD series are converted with spot EURUSD (`EUR=`).
Settlement prices are used for futures rather than last-traded prices (see the note in
`src/data_loader.py`).
