"""Market snapshot pulled 2026-12-14 from Yahoo Finance daily closes (6 months, 127 sessions).
Vol, beta and correlations use the last 90 daily log returns."""
import numpy as np

STATS = """SPY,703.81,-0.068,0.180,1.00
NVDA,125.94,-0.407,0.691,2.86
AAPL,333.82,0.126,0.215,0.51
MSFT,432.29,0.081,0.288,0.91
GOOGL,269.38,-0.271,0.372,1.11
AMZN,254.5,0.034,0.325,1.13
META,664.67,0.120,0.448,1.28
AVGO,354.37,-0.100,0.554,1.92
TSLA,367.47,-0.106,0.534,2.08
JPM,296.13,-0.073,0.209,0.74
V,431.08,0.331,0.215,0.42
UNH,341.25,-0.170,0.322,0.31
LLY,1362.93,0.207,0.300,0.34
JNJ,260.4,0.105,0.240,0.22
XOM,152.07,0.079,0.270,-0.22
CVX,197.92,0.097,0.254,-0.20
PG,173.28,0.152,0.190,-0.02
KO,93.42,0.155,0.171,-0.13
WMT,122.79,0.016,0.272,0.10
COST,1037.1,0.059,0.189,-0.06
HD,341.88,0.037,0.272,0.33
CAT,538.26,-0.424,0.445,1.68
GE,342.31,0.000,0.326,0.96
NEE,80.6,-0.064,0.200,0.13
LIN,507.16,-0.027,0.166,0.30
AMT,190.68,0.026,0.282,-0.01"""

CORR_ROWS = """13 22 36 29 33 49 60 30 6 -7 -5 -13 -12 -11 -24 -34 -10 -27 -6 56 32 -4 17 -28|50 20 28 17 2 12 46 31 11 27 44 -3 0 33 25 33 29 38 1 21 32 32 14|34 56 42 21 25 42 36 19 17 21 -16 -14 7 4 12 7 17 14 19 11 22 18|65 23 34 32 20 11 6 -7 2 -12 -20 -7 -11 -7 -6 -7 49 16 -4 22 -2|35 46 38 36 23 0 8 11 -32 -37 -8 -13 3 1 13 37 36 1 24 10|32 29 31 26 2 7 -13 -22 -17 -18 -18 -9 -19 2 28 27 -20 3 -7|57 23 -12 -9 -7 -18 -20 -28 -28 -45 -26 -32 -12 56 37 -22 -2 -21|27 9 1 9 1 -1 -3 -17 -18 -3 -14 2 54 27 -3 21 -14|51 32 36 45 1 7 25 17 34 29 39 32 54 36 30 21|40 41 33 -6 -1 48 48 35 35 49 -3 29 35 45 38|42 42 16 21 41 30 24 29 19 7 10 19 20 21|62 14 12 45 46 39 33 42 -14 14 24 17 19|7 7 52 43 45 37 34 -4 15 31 21 36|93 0 17 1 2 -26 0 -32 -2 3 -1|5 15 6 5 -18 1 -32 6 4 0|65 57 57 60 -19 10 57 46 35|48 56 47 -33 1 32 28 33|65 53 -19 18 39 28 29|46 -20 11 40 42 24|-16 31 54 48 29|40 -7 16 -20|14 19 -1|34 37|22|"""

SECTOR = {
    "NVDA": "Info Tech", "AAPL": "Info Tech", "MSFT": "Info Tech", "AVGO": "Info Tech",
    "GOOGL": "Comm Services", "META": "Comm Services",
    "AMZN": "Cons Discretionary", "TSLA": "Cons Discretionary", "HD": "Cons Discretionary",
    "JPM": "Financials", "V": "Financials",
    "UNH": "Health Care", "LLY": "Health Care", "JNJ": "Health Care",
    "XOM": "Energy", "CVX": "Energy",
    "PG": "Cons Staples", "KO": "Cons Staples", "WMT": "Cons Staples", "COST": "Cons Staples",
    "CAT": "Industrials", "GE": "Industrials",
    "NEE": "Utilities", "LIN": "Materials", "AMT": "Real Estate",
}

# Hypothetical starting portfolio ($500k) that has drifted toward large tech winners (percent weights, normalized below).
START_PCT = {
    "NVDA": 15, "AAPL": 8, "MSFT": 8, "GOOGL": 6, "AMZN": 6, "META": 6, "AVGO": 6, "TSLA": 5,
    "JPM": 3, "V": 3, "UNH": 2.5, "LLY": 3, "JNJ": 2, "XOM": 2, "CVX": 1.5, "PG": 1.5, "KO": 1.5,
    "WMT": 1.5, "COST": 1.5, "HD": 1.5, "CAT": 3, "GE": 2, "NEE": 1.5, "LIN": 1.5, "AMT": 1.5,
}
PORTFOLIO_VALUE = 500_000


def load():
    rows = [l.split(",") for l in STATS.splitlines()]
    names = [r[0] for r in rows]
    px = {r[0]: float(r[1]) for r in rows}
    ret6m = {r[0]: float(r[2]) for r in rows}
    vol = {r[0]: float(r[3]) for r in rows}
    beta = {r[0]: float(r[4]) for r in rows}
    tick = [n for n in names if n != "SPY"]
    n = len(tick)
    C = np.eye(n)
    for i, row in enumerate(CORR_ROWS.strip("|").split("|")):
        vals = [int(x) / 100 for x in row.split()]
        for j, v in enumerate(vals):
            C[i, i + 1 + j] = C[i + 1 + j, i] = v
    sd = np.array([vol[t] for t in tick])
    cov = C * np.outer(sd, sd)
    var_spy = vol["SPY"] ** 2
    cov_spy = np.array([beta[t] * var_spy for t in tick])
    return dict(tick=tick, px=px, ret6m=ret6m, vol=vol, beta=beta, corr=C, cov=cov,
                var_spy=var_spy, cov_spy=cov_spy)
