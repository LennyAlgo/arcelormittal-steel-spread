# ArcelorMittal and the steel spread

**Does an integrated steel mill's margin predict ArcelorMittal's share price, and what is the right hedge?**

This is a research project on European steel: building the hot-rolled coil / iron ore / coking coal spread from
futures, measuring how ArcelorMittal's equity is actually exposed to each input, backtesting a trading signal
honestly out of sample, and testing which hedges remove risk and which only look like they should.

**Main notebook:** [`notebooks/steel_spread_strategy.ipynb`](notebooks/steel_spread_strategy.ipynb) (committed with
all outputs).

---

## Key results

| | Sharpe | Max drawdown | Notes |
|---|---:|---:|---|
| **Signal on ArcelorMittal, out-of-sample 2024–25** (sector-hedged) | **1.01** | −20% | Parameters fixed on 2020–23, tested once |
| Buy & hold ArcelorMittal, same window | 0.63 | −27% | |
| Same signal, 8 European steelmakers, **2008–2025** | 0.60 | −41% | 95% CI 0.13–1.07; no re-tuning |
| … with volatility-targeted sizing (10%, 52w) | 0.67 | −25% | Improves Sharpe in 27/27 grid cells |

All results are weekly and net of 7.5 bps per side transaction costs.

![Out-of-sample equity curve](figures/fig2_out_of_sample.png)

## What I found

1. **Build the spread at production ratios.** One tonne of steel takes about 1.6 t of iron ore and 0.7 t of
   coking coal: `spread = HRC − 1.6·ore − 0.7·coal`, all in EUR/t. A 1:1 HRC-minus-ore spread is 99% correlated
   with HRC alone and says almost nothing about input costs.
2. **ArcelorMittal's shares are only weakly tied to steel futures.** Weekly beta to EU HRC futures is 0.24 with
   an R² of 3%. Iron ore is *positively* related to the share price, because rising ore signals strong Chinese
   demand, which outweighs the cost effect.
3. **A trend signal on steel prices does predict steel equities.** It works out of sample, is robust to costs
   (about 7 position changes a year), and replicates on all seven other European steelmakers with no re-tuning.
4. **It is a commodity-trend effect, not a margin effect.** HRC alone performs as well as the full spread, and a
   stainless-steel control group (little HRC exposure) does at least as well as the carbon producers. Over
   17 years the realistic Sharpe is about 0.6, not the 1.0 of the most recent window.
5. **Shorting HRC futures against the position is the wrong hedge.** It adds volatility and bets against the
   signal (Sharpe falls from 1.01 to 0.53 at equal notional). The sector index (STOXX 600 Basic Resources,
   beta ≈ 1, R² ≈ 0.4) is the hedge that actually removes risk.

![HRC hedge ratio sweep](figures/fig6_hrc_hedge.png)

## Lessons from auditing my first version

My first version of this strategy made money in the backtest, but it trailed simply holding the stock, and
rebuilding it properly showed that several of the usual backtesting traps had crept in. These are the fixes, and each one is now covered by a test in
[`tests/`](tests/test_steel_spread.py):

| Issue | Why it matters | Fix |
|---|---|---|
| **Inconsistent timing in the signal bands.** The entry rule mixed today's rolling mean with yesterday's rolling standard deviation. | Timing handled ad hoc in each step is how look-ahead bias gets into backtests. | Signals use data through *t* only, with one central one-period lag in `backtest()`. Tests check that a signal which sees the future fails once lagged, and that position sizing never uses future returns. |
| **Stale prices on an illiquid future.** The front-month EU HRC last-traded price repeats for days. | The rolling standard deviation collapses, so z-score thresholds fire on noise. | Use settlement prices and run the analysis weekly. |
| **Inner-joining markets with different holiday calendars.** | Silently drops days whenever any one exchange is closed, which distorts every rolling window. | Align on the union of calendars with a bounded forward-fill (`align_panel`). |
| **Mixing log and simple returns** in the equity curves. | The strategy and the benchmark curves were not comparable. | Simple returns throughout, compounded with `cumprod(1 + r)`. |
| **1:1 spread weights, no coking coal.** | The "spread" was really just the HRC price. | Production-ratio weights (1.6 ore, 0.7 coal), all legs in EUR. |
| **The intended two-leg trade was never tested.** The P&L only had the equity leg. | The hedge is the point of the trade. | Tested explicitly in notebook Section 7, which showed the HRC hedge does not work. |

## Repository layout

```
notebooks/steel_spread_strategy.ipynb   the full analysis, with outputs
src/steel_spread.py                     engine: spread, signals, backtest, hedging, sizing, stats
src/data_loader.py                      LSEG Workspace (Refinitiv) loader and currency handling
tests/test_steel_spread.py              60 checks on synthetic data with known answers
build_dataset.py                        fetch -> convert to EUR -> align -> cache
figures/                                charts exported by the notebook
```

## Methodology notes

* **No look-ahead:** a signal computed at the close of week *t* earns the return from *t* to *t+1*. The lag
  is applied once, in `backtest()`, so no signal function can introduce look-ahead.
* **Out-of-sample protocol:** 128 parameter combinations were evaluated on 2020–23, and the best was tested
  once on 2024–25. The out-of-sample result of *every* combination is reported as well, not just the winner
  (in-sample vs out-of-sample Sharpe correlation: 0.41). A mirror-image mean-reversion rule is included as a
  control and loses symmetrically.
* **Statistics:** OLS with heteroskedasticity-robust (HC1) standard errors; Lo (2002) standard errors for
  Sharpe ratios.
* **Hedging:** the sector hedge uses a rolling 52-week beta to .SXPP, lagged one period.

## Limitations

* Futures are front-month continuation series, so returns include roll effects a real position would not
  get exactly.
* Before 2020 the long-history test uses CME US Midwest HRC as a proxy (correlation 0.86 with EU HRC in levels,
  same signal position 81% of weeks). Section 232 tariffs distort US prices after 2018.
* Transaction costs are a flat assumption, and no borrow costs are modelled on the short side.

## Data

Prices come from LSEG Workspace (Refinitiv) and are **not redistributed** here because of licensing.
See [`data/README.md`](data/README.md) for the exact instruments and how to rebuild the dataset.

## Running it

```bash
pip install -r requirements.txt
pytest                                  # engine tests, no data needed
python build_dataset.py                 # needs an LSEG Workspace session
jupyter notebook notebooks/steel_spread_strategy.ipynb
```

---

**Author:** Lennert Van Steen · [LinkedIn](https://www.linkedin.com/in/lennert-van-steen-468407268)
