# Portfolio Rebalancer

Python tool that rebalances a 25-stock, $500K model portfolio to minimize tracking error against SPY while meeting position and sector caps.

## How it works
- Inputs: 6 months of daily closes (Yahoo Finance, through 2026-12-14) for 25 large-cap stocks plus SPY.
- Volatility, beta, and correlations are estimated from the last 90 trading days of log returns (`data.py`).
- Tracking error vs SPY uses a single-factor approximation: each stock's covariance with SPY is beta x SPY variance.
- `rebalance.py` solves a constrained optimization (SciPy SLSQP) with a turnover penalty, drops trades under 0.75% of the portfolio, re-solves, then rounds to whole shares.

## Constraints used
Info Tech at or below 30%, no single stock above 8%, long-only, about 10 trades.

## Result (hypothetical starting portfolio, not live money)
| Metric | Before | After |
|---|---|---|
| Tracking error vs SPY | 6.3% | 3.5% |
| Beta | 1.17 | 1.00 |
| Volatility | 21.8% | 18.3% |
| Info Tech weight | 39.4% | 29.7% |
| Largest position | 16.0% | 7.9% |

12 trades, about 16.6% one-way turnover.

## Limitations
- The starting portfolio is made up to show a drifted, tech-heavy book.
- Expected returns are CAPM assumptions (4% risk-free, 5% equity premium), so Sharpe ratios are illustrative.
- 90 days of data gives noisy covariance estimates. No taxes, trading costs, or benchmark sector weights are modeled.

## Run
```
pip install numpy scipy
python rebalance.py
```
