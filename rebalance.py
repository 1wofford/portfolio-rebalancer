"""Constraint-driven portfolio rebalancer.

Constraint (plain English): "Cut tracking error vs SPY. Cap Info Tech at 30%, any single stock at 8%,
long-only, and keep it to roughly 10 trades."
"""
import json
import numpy as np
from scipy.optimize import minimize
from data import load, SECTOR, START_PCT, PORTFOLIO_VALUE

RF, ERP = 0.04, 0.05           # CAPM assumptions: 4% risk-free, 5% equity risk premium
IT_CAP, NAME_CAP, MIN_TRADE = 0.30, 0.08, 0.0075
IT_INT, NAME_INT = 0.298, 0.079   # slightly tighter internally so whole-share rounding cannot breach the real caps

d = load()
T, n = d["tick"], len(d["tick"])
cov, cs, vs = d["cov"], d["cov_spy"], d["var_spy"]
beta = np.array([d["beta"][t] for t in T])
mu = RF + beta * ERP
px = np.array([d["px"][t] for t in T])
w0 = np.array([START_PCT[t] for t in T], float)
w0 /= w0.sum()
it = np.array([SECTOR[t] == "Info Tech" for t in T], float)


def te(w):
    return float(np.sqrt(max(w @ cov @ w - 2 * w @ cs + vs, 0)))


def metrics(w):
    r = float(w @ mu)
    v = float(np.sqrt(w @ cov @ w))
    return dict(expected_return=round(r, 4), volatility=round(v, 4), sharpe_ratio=round((r - RF) / v, 3),
                beta=round(float(w @ beta), 3), tracking_error_vs_spy=round(te(w), 4),
                top5_concentration=round(float(np.sort(w)[-5:].sum()), 4),
                info_tech_weight=round(float(w @ it), 4), max_position=round(float(w.max()), 4))


def solve(free, lam):
    idx = np.where(free)[0]
    m = len(idx)

    def build(x):
        w = w0.copy()
        w[idx] += x[:m] - x[m:]
        return w

    obj = lambda x: te(build(x)) ** 2 * 100 + lam * x.sum()
    cons = [
        {"type": "eq", "fun": lambda x: build(x).sum() - 1},
        {"type": "ineq", "fun": lambda x: IT_INT - build(x) @ it},
        {"type": "ineq", "fun": lambda x: NAME_INT - build(x)},
        {"type": "ineq", "fun": lambda x: build(x)},
    ]
    res = minimize(obj, np.zeros(2 * m), method="SLSQP", bounds=[(0, 1)] * (2 * m), constraints=cons,
                   options=dict(maxiter=500, ftol=1e-12))
    return build(res.x), res.success


# Pass 1: find which names want to move, with a turnover penalty
for lam in [0.02, 0.04, 0.06, 0.08, 0.10, 0.14]:
    w1, ok1 = solve(np.ones(n, bool), lam)
    movers = (np.abs(w1 - w0) >= MIN_TRADE) | (w0 > NAME_INT)
    if movers.sum() <= 12 and ok1:
        break
# Pass 2: re-solve with only those names free, no penalty, then round to whole shares
w2, ok2 = solve(movers, 0.0)
dollars = (w2 - w0) * PORTFOLIO_VALUE
shares = np.round(dollars / px).astype(int)
shares[np.abs(dollars) < MIN_TRADE * PORTFOLIO_VALUE * 0.5] = 0
hold0 = w0 * PORTFOLIO_VALUE / px
hold1 = hold0 + shares
w3 = hold1 * px / (hold1 * px).sum()

sec = lambda w: {s: round(float(sum(w[i] for i, t in enumerate(T) if SECTOR[t] == s)), 4) for s in sorted(set(SECTOR.values()))}
trades = []
for i in np.argsort(-np.abs(shares)):
    if shares[i] != 0:
        trades.append(dict(ticker=T[i], action="BUY" if shares[i] > 0 else "SELL", share_count=int(abs(shares[i])),
                           price=px[i], notional_usd=round(float(abs(shares[i]) * px[i])),
                           weight_before=round(float(w0[i]), 4), weight_after=round(float(w3[i]), 4)))
out = dict(as_of="2026-12-14", portfolio_value=PORTFOLIO_VALUE, positions=n, trades=trades, n_trades=len(trades),
           pre=metrics(w0), post=metrics(w3), sector_pre=sec(w0), sector_post=sec(w3),
           turnover_one_way=round(float(np.abs(w3 - w0).sum() / 2), 4),
           constraints=dict(it_cap=IT_CAP, name_cap=NAME_CAP,
                            it_ok=bool(w3 @ it <= IT_CAP + 1e-3), name_ok=bool(w3.max() <= NAME_CAP + 1e-3)),
           solver_ok=bool(ok1 and ok2), lam=lam)
json.dump(out, open("result.json", "w"), indent=1)
print(json.dumps(out, indent=1))
