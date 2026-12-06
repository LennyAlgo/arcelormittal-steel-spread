"""
Steel-spread strategy engine.

Signal thesis: ArcelorMittal's equity should respond to the gross margin of an
integrated mill, proxied by

    spread_t = HRC_t - w_ore * IronOre_t - w_coal * CokingCoal_t     [EUR / tonne]

with w_ore ~ 1.6 and w_coal ~ 0.7 (tonnes of input per tonne of crude steel).

Design notes / conventions, because these are where backtests usually go wrong:

  * All prices are EUR per tonne. The iron ore and coking coal legs are
    USD-denominated at source and must be converted; that is deliberate, not a
    unit error. ArcelorMittal buys ore and coal in USD but sells steel and
    reports in EUR, so a EUR-converted input leg is what actually squeezes its
    margin. `convert_to_eur` makes the conversion explicit and keeps the USD
    series alongside so the FX contribution can be inspected separately.

  * Returns are SIMPLE returns throughout, and equity curves compound them with
    cumprod(1 + r). Log returns are never mixed in. Mixing the two is a common
    and silent source of wrong equity curves.

  * A signal computed from data through the close of period t is applied to the
    return from t to t+1. This is enforced centrally in `backtest` via
    `positions.shift(signal_lag)`; individual signal functions must NOT shift.

  * `periods_per_year` is carried explicitly rather than inferred, so weekly and
    daily runs annualise correctly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "ols",
    "convert_to_eur",
    "align_panel",
    "data_quality_report",
    "build_spread",
    "zscore",
    "make_signal",
    "rolling_beta",
    "hedged_returns",
    "backtest",
    "performance_stats",
    "extract_trades",
    "trade_stats",
    "BacktestResult",
]


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def ols(y: pd.Series, X: pd.DataFrame, add_const: bool = True, robust: bool = True) -> dict:
    """Least squares with heteroskedasticity-robust (HC1) standard errors.

    Implemented directly (numpy + scipy) to keep the dependency footprint small
    and the maths visible.

    HC1 is the default because daily and weekly equity returns are fat-tailed
    and heteroskedastic, which makes classical standard errors too small and
    t-statistics too flattering.
    """
    dat = pd.concat([y.rename("__y"), X], axis=1).dropna()
    yv = dat["__y"].to_numpy(dtype=float)
    Xv = dat.drop(columns="__y").to_numpy(dtype=float)
    names = list(dat.drop(columns="__y").columns)
    if add_const:
        Xv = np.column_stack([np.ones(len(Xv)), Xv])
        names = ["const"] + names

    n, k = Xv.shape
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = XtX_inv @ Xv.T @ yv
    resid = yv - Xv @ beta
    dof = n - k

    if robust:
        # HC1: (X'X)^-1 X' diag(e^2) X (X'X)^-1, scaled by n/(n-k)
        meat = (Xv * (resid**2)[:, None]).T @ Xv
        cov = XtX_inv @ meat @ XtX_inv * (n / dof)
    else:
        cov = XtX_inv * (resid @ resid) / dof

    se = np.sqrt(np.diag(cov))
    tstat = beta / se
    from scipy import stats

    pval = 2 * stats.t.sf(np.abs(tstat), dof)

    tss = ((yv - yv.mean()) ** 2).sum()
    rss = (resid**2).sum()
    r2 = 1 - rss / tss if tss > 0 else np.nan
    adj_r2 = 1 - (1 - r2) * (n - 1) / dof if dof > 0 else np.nan

    return {
        "params": pd.Series(beta, index=names),
        "se": pd.Series(se, index=names),
        "t": pd.Series(tstat, index=names),
        "p": pd.Series(pval, index=names),
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "n": int(n),
        "table": pd.DataFrame(
            {"coef": beta, "se": se, "t": tstat, "p": pval}, index=names
        ),
    }


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def convert_to_eur(usd_series: pd.Series, eurusd: pd.Series) -> pd.Series:
    """Convert a USD/tonne series to EUR/tonne.

    `eurusd` is quoted as USD per 1 EUR (the market convention, e.g. 1.16), so
    the conversion divides. Both are aligned on the union of dates and the FX
    rate is forward-filled across days the commodity trades but FX does not.
    """
    fx = eurusd.reindex(usd_series.index.union(eurusd.index)).ffill()
    return (usd_series / fx.reindex(usd_series.index)).rename(usd_series.name)


def align_panel(
    frames: dict[str, pd.Series],
    how: str = "ffill",
    calendar: pd.DatetimeIndex | None = None,
    max_staleness: int | None = 5,
    require_all: bool = True,
) -> pd.DataFrame:
    """Align several price series onto one calendar.

    Inner-joining three series traded on three different holiday calendars
    (Amsterdam, EU futures, SGX) silently discards a large share of trading
    days at irregular intervals. That corrupts any
    rolling window, because a "15-day" window becomes an irregular ~30-calendar
    -day window.

    Parameters
    ----------
    frames
        Mapping of column name -> price series with a DatetimeIndex.
    how
        "ffill" reindexes onto the union of dates and forward-fills, preserving
        every day on which anything traded. "inner" reproduces the old
        behaviour and exists only for comparison.
    calendar
        Optional explicit index to align onto. Defaults to the union (ffill) or
        intersection (inner) of the inputs.
    max_staleness
        When forward-filling, refuse to carry a value more than this many
        periods. Guards against a dead series being propagated for months.
        None disables the limit.
    require_all
        True drops any date where some series is missing -- correct when every
        series is needed on every date. Set False when the inputs have
        different inception dates and you want each to start when it starts:
        with True, adding one short series (a contract launched in 2020, a
        stock that IPO'd in 2011) silently truncates the ENTIRE panel to that
        series' start, which can throw away a decade without warning.
    """
    frames = {k: v.sort_index() for k, v in frames.items()}
    for name, s in frames.items():
        if not isinstance(s.index, pd.DatetimeIndex):
            raise TypeError(f"{name!r} must have a DatetimeIndex, got {type(s.index)}")
        if s.index.has_duplicates:
            raise ValueError(f"{name!r} has duplicate dates")

    if how == "inner":
        idx = calendar
        if idx is None:
            idx = frames[list(frames)[0]].index
            for s in frames.values():
                idx = idx.intersection(s.index)
        out = pd.DataFrame({k: v.reindex(idx) for k, v in frames.items()})
        return out.dropna()

    if how != "ffill":
        raise ValueError("how must be 'ffill' or 'inner'")

    idx = calendar
    if idx is None:
        idx = frames[list(frames)[0]].index
        for s in frames.values():
            idx = idx.union(s.index)
    idx = pd.DatetimeIndex(idx).sort_values()

    cols = {}
    for name, s in frames.items():
        # Forward-fill only from each series' own first observation, so a late
        # starter is NaN before inception rather than back-filled.
        r = s.reindex(idx)
        r.loc[: r.first_valid_index()] = r.loc[: r.first_valid_index()]
        cols[name] = r.ffill(limit=max_staleness)
    out = pd.DataFrame(cols, index=idx)
    if require_all:
        # Drop the leading burn-in where some series has not started yet.
        return out.dropna()
    return out.dropna(how="all")


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column diagnostics, aimed at the failure modes that matter here.

    `max_repeat` is the headline number: EU HRC futures barely trade in the
    front month, so a last-traded-price feed repeats the same value for days.
    A rolling standard deviation over a near-constant series collapses toward
    zero, which makes any z-score threshold hair-trigger. Settlement prices
    should be preferred over last-trade for exactly this reason.
    """
    rows = {}
    for c in df.columns:
        s = df[c].astype(float)
        chg = s.diff()
        # Length of the longest run of identical consecutive prices.
        unchanged = chg.eq(0)
        runs = unchanged.ne(unchanged.shift()).cumsum()
        max_repeat = int(unchanged.groupby(runs).sum().max()) if len(s) else 0
        rows[c] = {
            "n": int(s.notna().sum()),
            "start": s.first_valid_index(),
            "end": s.last_valid_index(),
            "pct_unchanged": float(unchanged.mean()),
            "max_repeat": max_repeat,
            "min": float(s.min()),
            "max": float(s.max()),
            "ann_vol_pct": float(s.pct_change().std() * np.sqrt(252) * 100),
        }
    return pd.DataFrame(rows).T


def build_spread(
    df: pd.DataFrame,
    hrc: str = "HRC_EUR",
    ore: str = "IronOre_EUR",
    coal: str | None = "CokingCoal_EUR",
    w_ore: float = 1.6,
    w_coal: float = 0.7,
) -> pd.Series:
    """Integrated-mill metal spread in EUR per tonne of steel.

    With w_ore = 1.0 and no coal term (a naive 1:1 construction), HRC at ~580
    dominates ore at ~90 and the "spread" is essentially the HRC price with a
    small wobble -- the ore leg contributes almost none of the variance.
    """
    spread = df[hrc].astype(float) - w_ore * df[ore].astype(float)
    if coal is not None:
        if coal not in df.columns:
            raise KeyError(
                f"{coal!r} not in frame; pass coal=None to build the "
                f"ore-only spread. Available: {list(df.columns)}"
            )
        spread = spread - w_coal * df[coal].astype(float)
    return spread.rename("Spread")


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------


def zscore(s: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """Rolling z-score. Uses data through t inclusive; `backtest` applies the lag.

    Note the standard deviation is of the spread LEVEL. The level is strongly
    non-stationary (it ran from ~618 to ~489 over the sample), so with a short
    window the rolling mean tracks the level closely and the z-score is mostly
    noise. Longer windows are more meaningful here than short ones (e.g. 15 days).
    """
    min_periods = min_periods or window
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    # A dead-flat window gives sd == 0 -> +/-inf. Treat as "no information".
    z = (s - mu) / sd.replace(0.0, np.nan)
    return z.rename("z")


def make_signal(
    spread: pd.Series,
    kind: str = "level",
    window: int = 60,
    threshold: float = 1.0,
    hold: bool = True,
    mom_window: int = 20,
) -> pd.Series:
    """Map the spread to a target position in {-1, 0, +1}.

    kind
        "level"   long when margin is unusually WIDE (z > +threshold), short
                  when unusually narrow. Economic intuition: fat margins are
                  good for the steelmaker.
        "change"  long when the margin has EXPANDED over `mom_window` periods.
                  Expresses the same economics without the z-score's built-in
                  decay, and is the spec I would expect to work best if the
                  thesis holds.
        "revert"  the exact opposite of "level" -- fade stretched margins. This
                  is what a Bollinger-style mean-reversion rule (MA +/- k*sigma)
                  would naturally imply, and it contradicts the economic story. Included as the null/mirror case: if "level"
                  makes money and "revert" loses a similar amount, the effect
                  is real; if both drift around zero, the spread carries no
                  information at this horizon.
    hold
        True  -> stop-and-reverse: carry the last non-zero position until the
                 opposite band triggers.
        False -> flat whenever the signal is inside the bands.

    Returns the TARGET position at each date, unlagged.
    """
    if kind in ("level", "revert"):
        z = zscore(spread, window)
        raw = pd.Series(0.0, index=spread.index)
        raw[z > threshold] = 1.0
        raw[z < -threshold] = -1.0
        if kind == "revert":
            raw = -raw
    elif kind == "change":
        chg = spread.diff(mom_window)
        # Scale by the rolling vol of that change so `threshold` means the same
        # thing across regimes.
        sd = chg.rolling(window, min_periods=window).std().replace(0.0, np.nan)
        z = chg / sd
        raw = pd.Series(0.0, index=spread.index)
        raw[z > threshold] = 1.0
        raw[z < -threshold] = -1.0
    else:
        raise ValueError(f"unknown kind {kind!r}")

    # Blank out the warm-up window rather than letting NaN z-scores read as 0.
    valid = z.notna()
    raw[~valid] = np.nan

    if hold:
        raw = raw.replace(0.0, np.nan).ffill()
    return raw.fillna(0.0).rename("position")


# ---------------------------------------------------------------------------
# Hedging
# ---------------------------------------------------------------------------


def combine_signals(positions: dict[str, pd.Series] | pd.DataFrame,
                    min_active: int = 1) -> pd.Series:
    """Equal-weight average of several +/-1 position series.

    Equal weights on purpose. Fitting weights to past performance is the single
    easiest way to overfit a thin sample, and with ~49 independent decisions
    there is nothing to fit them on. The output is continuous in [-1, +1]:
    full size only when every factor agrees, smaller when they disagree, which
    is the behaviour you want from a vote.
    """
    P = pd.DataFrame(positions)
    active = P.notna().sum(axis=1)
    out = P.mean(axis=1, skipna=True)
    out[active < min_active] = np.nan
    return out.rename("position")


def vol_target(
    positions: pd.Series,
    asset_ret: pd.Series,
    target_vol: float = 0.15,
    lookback: int = 26,
    periods_per_year: int = 52,
    max_leverage: float = 2.0,
    min_periods: int | None = None,
) -> pd.Series:
    """Scale positions so realised volatility tracks `target_vol` annualised.

    Addresses the strategy's real weakness -- a 40% drawdown -- rather than its
    average return. Sizing is set from the trailing volatility of what the unit
    strategy actually earned, through t only, so there is no look-ahead: the
    scale applied at t is computed from returns up to and including t, and
    `backtest` then lags the whole position by one period.

    `max_leverage` caps the scale so a quiet patch cannot lever into the next
    volatile one.
    """
    min_periods = min_periods or max(4, lookback // 2)
    gross = (positions.shift(1) * asset_ret).rename("gross")
    rv = gross.rolling(lookback, min_periods=min_periods).std() * np.sqrt(periods_per_year)
    scale = (target_vol / rv.replace(0.0, np.nan)).clip(upper=max_leverage)
    return (positions * scale.fillna(0.0)).rename("position")


def rolling_beta(
    asset: pd.Series, bench: pd.Series, window: int = 120, min_periods: int | None = None
) -> pd.Series:
    """Rolling OLS beta of asset returns on benchmark returns, lagged one period.

    Lagged so that the beta used to hedge the return from t to t+1 is estimated
    only on data available at t.
    """
    min_periods = min_periods or window
    cov = asset.rolling(window, min_periods=min_periods).cov(bench)
    var = bench.rolling(window, min_periods=min_periods).var()
    return (cov / var.replace(0.0, np.nan)).shift(1).rename("beta")


def hedged_returns(
    asset_ret: pd.Series, bench_ret: pd.Series, beta: pd.Series | float
) -> pd.Series:
    """Return of a long-asset / short-beta*benchmark package.

    This strips out the term that dominates an outright ArcelorMittal position:
    MT is a high-beta cyclical, so an always-long-or-short outright position
    carries a large permanent equity beta whose P&L has nothing to do with the
    steel spread. Hedging leaves only the part the signal is meant to predict.
    """
    if isinstance(beta, pd.Series):
        beta = beta.reindex(asset_ret.index)
    return (asset_ret - beta * bench_ret.reindex(asset_ret.index)).rename("hedged")


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


@dataclass
class BacktestResult:
    positions: pd.Series
    gross: pd.Series
    net: pd.Series
    costs: pd.Series
    equity: pd.Series
    benchmark: pd.Series | None
    periods_per_year: int
    meta: dict = field(default_factory=dict)

    def stats(self) -> pd.Series:
        return performance_stats(self.net, self.periods_per_year, self.positions)


def backtest(
    positions: pd.Series,
    asset_ret: pd.Series,
    cost_bps: float = 7.5,
    periods_per_year: int = 52,
    signal_lag: int = 1,
    benchmark_ret: pd.Series | None = None,
) -> BacktestResult:
    """Apply target positions to realised returns, net of turnover costs.

    `signal_lag=1` means a position decided from information through the close
    of t earns the return from t to t+1. The lag is applied here, once, so that
    signal functions cannot accidentally introduce look-ahead.

    `cost_bps` is charged on |change in position| per period. A stop-and-reverse
    flip moves the position by 2.0, so it is charged twice -- which is correct,
    since a flip is a sale and a purchase.
    """
    pos = positions.reindex(asset_ret.index).fillna(0.0).shift(signal_lag).fillna(0.0)
    gross = (pos * asset_ret).rename("gross")
    turnover = pos.diff().abs().fillna(pos.abs())
    costs = (turnover * cost_bps / 1e4).rename("costs")
    net = (gross - costs).rename("net")
    equity = (1.0 + net).cumprod().rename("equity")
    bench = None
    if benchmark_ret is not None:
        bench = (1.0 + benchmark_ret.reindex(asset_ret.index).fillna(0.0)).cumprod()
        bench = bench.rename("benchmark")
    return BacktestResult(
        positions=pos,
        gross=gross,
        net=net,
        costs=costs,
        equity=equity,
        benchmark=bench,
        periods_per_year=periods_per_year,
        meta={"cost_bps": cost_bps, "signal_lag": signal_lag},
    )


def performance_stats(
    returns: pd.Series, periods_per_year: int = 52, positions: pd.Series | None = None
) -> pd.Series:
    """Annualised performance summary.

    Sharpe is annualised by sqrt(periods_per_year) and reported excess of zero;
    pass returns already net of a risk-free rate if that matters to you.
    """
    r = returns.dropna().astype(float)
    if len(r) < 2:
        return pd.Series(dtype=float)

    equity = (1.0 + r).cumprod()
    years = len(r) / periods_per_year
    total = equity.iloc[-1] - 1.0
    cagr = equity.iloc[-1] ** (1.0 / years) - 1.0 if years > 0 else np.nan
    vol = r.std() * np.sqrt(periods_per_year)
    sharpe = (r.mean() * periods_per_year) / vol if vol > 0 else np.nan

    downside = r[r < 0].std() * np.sqrt(periods_per_year)
    sortino = (r.mean() * periods_per_year) / downside if downside > 0 else np.nan

    dd = equity / equity.cummax() - 1.0
    max_dd = dd.min()

    out = {
        "n_periods": len(r),
        "years": years,
        "total_return": total,
        "cagr": cagr,
        "ann_vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": cagr / abs(max_dd) if max_dd < 0 else np.nan,
        "hit_rate": float((r > 0).mean()),
        "skew": float(r.skew()),
    }
    if positions is not None:
        p = positions.reindex(r.index).fillna(0.0)
        out["turnover_per_year"] = float(p.diff().abs().sum() / years) if years else np.nan
        out["pct_time_long"] = float((p > 0).mean())
        out["pct_time_short"] = float((p < 0).mean())
        out["pct_time_flat"] = float((p == 0).mean())
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Trade accounting
# ---------------------------------------------------------------------------


def extract_trades(positions: pd.Series, price: pd.Series) -> pd.DataFrame:
    """Split a position series into discrete trades, priced on the traded asset.

    Trades are grouped by contiguous runs of the same non-zero position, and
    P&L is measured on the asset actually traded rather than on the spread,
    which is only the signal.
    """
    pos = positions.reindex(price.index).fillna(0.0)
    grp = pos.ne(pos.shift()).cumsum()
    trades = []
    for _, block in pos.groupby(grp):
        side = block.iloc[0]
        if side == 0:
            continue
        start, end = block.index[0], block.index[-1]
        # Entered at the close preceding the first held period; exited at the
        # close of the last held period.
        prior = price.index.get_indexer([start])[0] - 1
        if prior < 0:
            continue
        entry_px, exit_px = float(price.iloc[prior]), float(price.loc[end])
        ret = side * (exit_px / entry_px - 1.0)
        trades.append(
            {
                "entry_date": price.index[prior],
                "exit_date": end,
                "side": int(np.sign(side)),
                "entry_price": entry_px,
                "exit_price": exit_px,
                "periods_held": len(block),
                "return_pct": ret,
            }
        )
    return pd.DataFrame(trades)


def trade_stats(trades: pd.DataFrame) -> pd.Series:
    """Win rate and profit factor.

    Profit factor is sum(wins) / |sum(losses)|, which (unlike the average
    win/loss ratio) accounts for how many winners there are relative to losers.
    """
    if trades.empty:
        return pd.Series(dtype=float)
    r = trades["return_pct"].astype(float)
    wins, losses = r[r > 0], r[r < 0]
    gross_win, gross_loss = wins.sum(), abs(losses.sum())
    return pd.Series(
        {
            "n_trades": len(r),
            "win_rate": float((r > 0).mean()),
            "avg_win": float(wins.mean()) if len(wins) else np.nan,
            "avg_loss": float(losses.mean()) if len(losses) else np.nan,
            "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else np.inf,
            "best": float(r.max()),
            "worst": float(r.min()),
            "avg_periods_held": float(trades["periods_held"].mean()),
        }
    )
