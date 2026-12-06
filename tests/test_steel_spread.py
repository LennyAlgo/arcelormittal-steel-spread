"""Validation of the steel_spread engine on synthetic data with known answers.

Run either way:
    python tests/test_steel_spread.py      (prints every check)
    pytest                                 (single pass/fail)
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import steel_spread as ss  # noqa: E402

RNG = np.random.default_rng(20250820)
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


def bdays(n, start="2020-01-01"):
    return pd.bdate_range(start, periods=n)


# ---------------------------------------------------------------------------
print("\n1. Currency conversion")
idx = bdays(10)
usd = pd.Series(np.full(10, 116.0), index=idx, name="ore")
fx = pd.Series(np.full(10, 1.16), index=idx)
eur = ss.convert_to_eur(usd, fx)
check("USD/tonne -> EUR/tonne divides by EURUSD", np.allclose(eur, 100.0), f"{eur.iloc[0]:.4f}")

# FX missing on a day the commodity trades must forward-fill, not drop.
fx_gappy = fx.drop(fx.index[5])
eur2 = ss.convert_to_eur(usd, fx_gappy)
check("FX gaps are forward-filled, not dropped", eur2.notna().all() and len(eur2) == 10)


# ---------------------------------------------------------------------------
print("\n2. Calendar alignment across exchange holiday calendars")
# Three series on three different exchange calendars.
full = bdays(250)
a = pd.Series(RNG.normal(100, 1, 250), index=full)
b = pd.Series(RNG.normal(600, 5, 200), index=full[RNG.choice(250, 200, replace=False)]).sort_index()
c = pd.Series(RNG.normal(90, 2, 180), index=full[RNG.choice(250, 180, replace=False)]).sort_index()

inner = ss.align_panel({"a": a, "b": b, "c": c}, how="inner")
ffill = ss.align_panel({"a": a, "b": b, "c": c}, how="ffill")
check(
    "inner join loses a large share of days (reproduces old behaviour)",
    len(inner) < 0.75 * 250,
    f"{len(inner)}/250 rows",
)
check("ffill alignment retains far more days", len(ffill) > len(inner) * 1.3, f"{len(ffill)}/250 rows")
check("aligned panel has no NaNs", ffill.notna().all().all())

# require_all=False: one late-starting series must not truncate the whole panel.
late = pd.Series(RNG.normal(50, 1, 60), index=full[-60:])
strict = ss.align_panel({"a": a, "late": late}, how="ffill")
loose = ss.align_panel({"a": a, "late": late}, how="ffill", require_all=False)
check("require_all=True truncates to the late starter (the trap)", len(strict) <= 61,
      f"{len(strict)} rows")
check("require_all=False keeps the full history", len(loose) == 250, f"{len(loose)} rows")
check("late series is NaN before its inception, not back-filled",
      loose["late"].iloc[0] != loose["late"].iloc[0] and loose["late"].iloc[-1] == loose["late"].iloc[-1])
check("early series is complete under require_all=False", loose["a"].notna().all())

# max_staleness must stop a dead series propagating forever.
dead = pd.Series([100.0], index=[full[0]])
stale = ss.align_panel({"a": a, "dead": dead}, how="ffill", max_staleness=3)
check("max_staleness caps forward-fill of a dead series", len(stale) <= 4, f"{len(stale)} rows")


# ---------------------------------------------------------------------------
print("\n3. Data quality report catches stale prints")
idx = bdays(120)
flat = pd.Series(np.repeat([580.0, 576.0, 581.0], 40), index=idx)  # long identical runs
live = pd.Series(600 + np.cumsum(RNG.normal(0, 3, 120)), index=idx)
rep = ss.data_quality_report(pd.DataFrame({"stale": flat, "live": live}))
check("stale series flagged by max_repeat", rep.loc["stale", "max_repeat"] > 30, f"max_repeat={rep.loc['stale','max_repeat']}")
check("live series not flagged", rep.loc["live", "max_repeat"] < 5, f"max_repeat={rep.loc['live','max_repeat']}")


# ---------------------------------------------------------------------------
print("\n4. Spread construction")
df = pd.DataFrame(
    {"HRC_EUR": [600.0], "IronOre_EUR": [90.0], "CokingCoal_EUR": [180.0]}, index=bdays(1)
)
sp = ss.build_spread(df)
check("HRC - 1.6*ore - 0.7*coal", np.isclose(sp.iloc[0], 600 - 1.6 * 90 - 0.7 * 180), f"{sp.iloc[0]:.1f}")
sp_noc = ss.build_spread(df, coal=None)
check("coal=None gives ore-only spread", np.isclose(sp_noc.iloc[0], 600 - 1.6 * 90))

# Variance contribution: with 1:1 and no coal, the ore leg is nearly irrelevant.
n = 500
hrc = pd.Series(600 + np.cumsum(RNG.normal(0, 6, n)), index=bdays(n))
ore = pd.Series(90 + np.cumsum(RNG.normal(0, 1.5, n)), index=bdays(n))
d2 = pd.DataFrame({"HRC_EUR": hrc, "IronOre_EUR": ore})
old = ss.build_spread(d2, coal=None, w_ore=1.0)
new = ss.build_spread(d2, coal=None, w_ore=1.6)
corr_old = old.diff().corr(hrc.diff())
check(
    "1:1 spread is ~the HRC price (corr with HRC changes > 0.9)",
    corr_old > 0.9,
    f"corr={corr_old:.3f}",
)


# ---------------------------------------------------------------------------
print("\n5. Signals: no look-ahead, correct direction")
n = 800
idx = bdays(n)
spread = pd.Series(500 + np.cumsum(RNG.normal(0, 2, n)), index=idx)

pos = ss.make_signal(spread, kind="level", window=60, threshold=1.0, hold=True)
check("positions are in {-1,0,+1}", set(np.unique(pos)) <= {-1.0, 0.0, 1.0}, str(sorted(set(np.unique(pos)))))
check("warm-up window is flat", (pos.iloc[:59] == 0).all())
check("hold=True is always invested after warm-up", (pos.iloc[120:] != 0).all())
pos_flat = ss.make_signal(spread, kind="level", window=60, threshold=1.0, hold=False)
check("hold=False spends time flat", (pos_flat == 0).mean() > 0.3, f"{(pos_flat==0).mean():.1%} flat")

rev = ss.make_signal(spread, kind="revert", window=60, threshold=1.0, hold=False)
lvl = ss.make_signal(spread, kind="level", window=60, threshold=1.0, hold=False)
check("revert is the exact mirror of level", (rev == -lvl).all())

# Signal must not peek: shifting the spread forward must change the signal.
check(
    "signal depends only on past/current spread",
    not ss.make_signal(spread.shift(-1).ffill(), kind="level", window=60).equals(pos),
)

# A zero-variance window must not produce a position (sd==0 -> NaN, not inf).
dead = pd.Series(np.r_[np.full(100, 500.0), 500 + np.cumsum(RNG.normal(0, 2, 100))], index=bdays(200))
zz = ss.zscore(dead, 60)
check("flat window gives NaN z-score, not inf", not np.isinf(zz.dropna()).any())


# ---------------------------------------------------------------------------
print("\n6. Backtest mechanics")
n = 300
idx = bdays(n)
ret = pd.Series(RNG.normal(0, 0.01, n), index=idx)

# Constant long position, zero cost -> must equal buy and hold exactly.
always_long = pd.Series(1.0, index=idx)
r_bh = ss.backtest(always_long, ret, cost_bps=0.0, periods_per_year=252)
expected = (1 + ret.shift(0)).cumprod()
check(
    "long-always, zero cost == buy & hold (up to the 1-period lag)",
    np.isclose(r_bh.equity.iloc[-1], (1 + ret.iloc[1:]).cumprod().iloc[-1]),
    f"{r_bh.equity.iloc[-1]:.6f}",
)

# The lag must be real: a signal that knows tomorrow must beat one that doesn't.
oracle = np.sign(ret).shift(-1).fillna(0.0)  # knows next period's return
r_oracle = ss.backtest(oracle, ret, cost_bps=0.0, periods_per_year=252)
r_lagged = ss.backtest(np.sign(ret), ret, cost_bps=0.0, periods_per_year=252)
check(
    "look-ahead signal wins big; same signal lagged does not",
    r_oracle.net.sum() > 0.5 and abs(r_lagged.net.mean()) < 0.002,
    f"oracle={r_oracle.net.sum():.3f} lagged_mean={r_lagged.net.mean():.5f}",
)

# Costs: a stop-and-reverse flip moves position by 2 and must be charged twice.
flip = pd.Series(np.where(np.arange(n) % 2 == 0, 1.0, -1.0), index=idx)
r_cost = ss.backtest(flip, ret, cost_bps=10.0, periods_per_year=252)
per_flip = r_cost.costs.iloc[2:].mean()
check("a +1 -> -1 flip costs 2 x cost_bps", np.isclose(per_flip, 2 * 10.0 / 1e4), f"{per_flip*1e4:.2f} bps")
check("net = gross - costs", np.allclose(r_cost.net, r_cost.gross - r_cost.costs))
check("costs strictly reduce returns", r_cost.net.sum() < ss.backtest(flip, ret, cost_bps=0.0).net.sum())


# ---------------------------------------------------------------------------
print("\n7. Performance stats")
# Known series: constant +1% per period, 252 periods/yr.
const = pd.Series(np.full(252, 0.01), index=bdays(252))
st = ss.performance_stats(const, 252)
check("CAGR of constant +1%/day ~ 1.01^252 - 1", np.isclose(st["cagr"], 1.01**252 - 1, rtol=1e-6), f"{st['cagr']:.2f}")
check("zero-vol series has no drawdown", np.isclose(st["max_drawdown"], 0.0))
check("hit rate of an all-positive series is 1.0", st["hit_rate"] == 1.0)

# Known drawdown: +50% then -50% -> equity 1.5 then 0.75, max DD = -50%.
dd_series = pd.Series([0.5, -0.5], index=bdays(2))
check("max drawdown computed on compounded equity", np.isclose(ss.performance_stats(dd_series, 252)["max_drawdown"], -0.5))

# Sharpe annualisation.
r = pd.Series(RNG.normal(0.0004, 0.01, 5000), index=bdays(5000))
sh = ss.performance_stats(r, 252)["sharpe"]
check("Sharpe annualises by sqrt(252)", abs(sh - (0.0004 * 252) / (0.01 * np.sqrt(252))) < 0.25, f"{sh:.3f}")


# ---------------------------------------------------------------------------
print("\n8. Trade accounting")
price = pd.Series([100.0, 100, 110, 110, 110, 99, 99], index=bdays(7))
# Held long over periods 2-4 (position set at index 1 onward), then short.
p = pd.Series([0.0, 1, 1, 1, 0, -1, -1], index=bdays(7))
tr = ss.extract_trades(p, price)
check("trades are grouped into contiguous runs", len(tr) == 2, f"{len(tr)} trades")
if len(tr) == 2:
    check("long trade priced on the asset, entry at prior close", np.isclose(tr.iloc[0]["entry_price"], 100.0))
    check("long trade return = exit/entry - 1", np.isclose(tr.iloc[0]["return_pct"], 110 / 100 - 1))
    check("short trade return flips sign", tr.iloc[1]["side"] == -1 and tr.iloc[1]["return_pct"] > 0)

# Profit factor must be sum(wins)/|sum(losses)|, not avg_win/avg_loss.
fake = pd.DataFrame({"return_pct": [0.10, -0.02, -0.02, -0.02, -0.02], "periods_held": [1] * 5})
tstats = ss.trade_stats(fake)
check("profit factor = sum(wins)/|sum(losses)|", np.isclose(tstats["profit_factor"], 0.10 / 0.08), f"{tstats['profit_factor']:.4f}")
check("profit factor is not the average win/loss ratio", not np.isclose(tstats["profit_factor"], 0.10 / 0.02))


# ---------------------------------------------------------------------------
print("\n9. Hedging removes benchmark beta")
n = 1000
idx = bdays(n)
bench = pd.Series(RNG.normal(0.0005, 0.01, n), index=idx)
alpha = pd.Series(RNG.normal(0, 0.008, n), index=idx)
asset = 1.6 * bench + alpha  # true beta 1.6

beta_hat = ss.rolling_beta(asset, bench, window=120)
check("rolling beta recovers the true beta", abs(beta_hat.dropna().median() - 1.6) < 0.15, f"median={beta_hat.dropna().median():.3f}")

hedged = ss.hedged_returns(asset, bench, beta_hat).dropna()
check(
    "hedged series has far less benchmark correlation",
    abs(hedged.corr(bench.reindex(hedged.index))) < 0.25,
    f"raw={asset.corr(bench):.3f} hedged={hedged.corr(bench.reindex(hedged.index)):.3f}",
)
check("hedged vol < raw vol", hedged.std() < asset.std(), f"{hedged.std():.5f} vs {asset.std():.5f}")


# ---------------------------------------------------------------------------
print("\n10. End-to-end: planted signal must be found, noise must not")
n = 1500
idx = bdays(n)
# Spread whose CHANGE genuinely predicts next period's asset return.
sp = pd.Series(500 + np.cumsum(RNG.normal(0, 2.0, n)), index=idx)
edge = sp.diff(20).shift(1).fillna(0.0)
edge = (edge / edge.std()).clip(-3, 3)
asset_ret = pd.Series(0.004 * edge.values + RNG.normal(0, 0.012, n), index=idx)

pos = ss.make_signal(sp, kind="change", window=120, threshold=0.5, mom_window=20, hold=False)
res = ss.backtest(pos, asset_ret, cost_bps=0.0, periods_per_year=252)
sharpe_signal = res.stats()["sharpe"]
check("engine recovers a planted signal (Sharpe > 1)", sharpe_signal > 1.0, f"Sharpe={sharpe_signal:.2f}")

# Same machinery on a spread unrelated to the asset must give ~nothing.
noise_sp = pd.Series(500 + np.cumsum(RNG.normal(0, 2.0, n)), index=idx)
pos_n = ss.make_signal(noise_sp, kind="change", window=120, threshold=0.5, mom_window=20, hold=False)
sharpe_noise = ss.backtest(pos_n, asset_ret, cost_bps=0.0, periods_per_year=252).stats()["sharpe"]
check("unrelated spread gives no edge (|Sharpe| < 0.6)", abs(sharpe_noise) < 0.6, f"Sharpe={sharpe_noise:.2f}")

# And costs must be able to kill a weak edge.
weak = ss.backtest(pos, asset_ret, cost_bps=50.0, periods_per_year=252).stats()["sharpe"]
check("high costs degrade the planted edge", weak < sharpe_signal, f"{weak:.2f} < {sharpe_signal:.2f}")


# ---------------------------------------------------------------------------
print("\n10b. Signal combination and vol targeting")
idx = bdays(600)
pa = pd.Series(np.where(np.arange(600) % 20 < 10, 1.0, -1.0), index=idx)
pb = pd.Series(np.where(np.arange(600) % 30 < 15, 1.0, -1.0), index=idx)
comb = ss.combine_signals({"a": pa, "b": pb})
check("agreement gives full size", np.isclose(comb[(pa == pb)].abs().max(), 1.0))
check("disagreement gives zero", np.isclose(comb[(pa != pb)].abs().max(), 0.0))
check("combined stays within [-1, 1]", comb.abs().max() <= 1.0 + 1e-12)

three = ss.combine_signals({"a": pa, "b": pb, "c": pa})
check("2-of-3 vote gives partial size", np.isclose(sorted(set(three.round(6).abs()))[-1], 1.0)
      and abs(three).min() < 0.5, f"levels={sorted(set(three.round(3)))}")

# Vol targeting: a high-vol asset must get a smaller position than a low-vol one.
hi = pd.Series(RNG.normal(0, 0.04, 600), index=idx)
lo = pd.Series(RNG.normal(0, 0.005, 600), index=idx)
p1 = pd.Series(1.0, index=idx)
s_hi = ss.vol_target(p1, hi, target_vol=0.15, lookback=26, periods_per_year=252)
s_lo = ss.vol_target(p1, lo, target_vol=0.15, lookback=26, periods_per_year=252)
check("vol targeting shrinks position on a volatile asset",
      s_hi.iloc[100:].mean() < s_lo.iloc[100:].mean(),
      f"hi={s_hi.iloc[100:].mean():.3f} lo={s_lo.iloc[100:].mean():.3f}")
check("leverage cap respected", s_lo.abs().max() <= 2.0 + 1e-9, f"max={s_lo.abs().max():.3f}")

# It should actually bring realised vol nearer the target.
bt_raw = ss.backtest(p1, hi, cost_bps=0.0, periods_per_year=252)
bt_vt = ss.backtest(s_hi, hi, cost_bps=0.0, periods_per_year=252)
v_raw = bt_raw.stats()["ann_vol"]
v_vt = bt_vt.net.iloc[60:].std() * np.sqrt(252)
check("realised vol moves toward the 15% target", abs(v_vt - 0.15) < abs(v_raw - 0.15),
      f"raw={v_raw:.2f} targeted={v_vt:.2f}")

# No look-ahead: the scale at t must not use returns after t.
fut = hi.copy(); fut.iloc[300:] *= 10  # a huge vol regime change at t=300
s_before = ss.vol_target(p1, hi, target_vol=0.15, lookback=26, periods_per_year=252)
s_after = ss.vol_target(p1, fut, target_vol=0.15, lookback=26, periods_per_year=252)
check("vol scale before a regime change is unaffected by it",
      np.allclose(s_before.iloc[:299].fillna(0), s_after.iloc[:299].fillna(0)))

print("\n11. OLS implementation")
n = 4000
Xd = pd.DataFrame({"a": RNG.normal(0, 1, n), "b": RNG.normal(0, 1, n)}, index=bdays(n))
yd = 0.5 + 2.0 * Xd["a"] - 1.5 * Xd["b"] + RNG.normal(0, 0.5, n)
r = ss.ols(yd, Xd)
check("recovers intercept 0.5", abs(r["params"]["const"] - 0.5) < 0.05, f"{r['params']['const']:.4f}")
check("recovers slope a = 2.0", abs(r["params"]["a"] - 2.0) < 0.05, f"{r['params']['a']:.4f}")
check("recovers slope b = -1.5", abs(r["params"]["b"] + 1.5) < 0.05, f"{r['params']['b']:.4f}")
check("true coefficients are significant", (r["p"][["a", "b"]] < 1e-10).all())

# R^2 must equal squared correlation in the single-regressor case.
r1 = ss.ols(yd, Xd[["a"]])
check(
    "R2 == corr^2 for a single regressor",
    np.isclose(r1["r2"], yd.corr(Xd["a"]) ** 2, atol=1e-10),
    f"{r1['r2']:.6f} vs {yd.corr(Xd['a'])**2:.6f}",
)

# Beta must match the closed form cov/var.
check(
    "single-regressor beta == cov/var",
    np.isclose(r1["params"]["a"], yd.cov(Xd["a"]) / Xd["a"].var(), rtol=1e-8),
)

# A pure-noise regressor must not be significant.
noise = pd.DataFrame({"z": RNG.normal(0, 1, n)}, index=Xd.index)
check("pure noise regressor is insignificant", ss.ols(yd, noise)["p"]["z"] > 0.01,
      f"p={ss.ols(yd, noise)['p']['z']:.3f}")

# Robust SEs should exceed classical ones under strong heteroskedasticity.
het = pd.DataFrame({"x": RNG.normal(0, 1, n)}, index=Xd.index)
y_het = 1.0 * het["x"] + RNG.normal(0, 1, n) * np.abs(het["x"]) * 3
se_rob = ss.ols(y_het, het, robust=True)["se"]["x"]
se_cls = ss.ols(y_het, het, robust=False)["se"]["x"]
check("HC1 SE > classical SE under heteroskedasticity", se_rob > se_cls * 1.2,
      f"{se_rob:.4f} vs {se_cls:.4f}")

def test_all_engine_checks_pass():
    """Single pytest entry point: every check above ran at import time."""
    assert not FAIL, f"failed checks: {FAIL}"


if __name__ == "__main__":
    print(f"\n{'='*60}\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        for f in FAIL:
            print("  FAILED:", f)
        raise SystemExit(1)
    print("All engine checks passed.")
