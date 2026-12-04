# Continuous Futures Are Never Neutral

**DST-safe session rollovers, causal contract handoffs, and the arithmetic of roll adjustment**

hontie, Modeus Lab
December 2026

---

## Abstract

A continuous futures series does not exist on the exchange; it is a synthetic construction stitched from expiring contracts. Every design choice in that stitch—when the roll triggers, whether the adjustment is additive or multiplicative, and how trading sessions roll across daylight saving transitions—changes the returns, volatility, and indicator triggers seen by downstream models. `rollstitch` implements DST-safe CME Globex session boundaries, strictly causal next-session volume and open-interest roll selection, and side-by-side distortion diagnostics across unadjusted, back-adjusted, and ratio-adjusted series in Polars.

---

## 1. Why vendor roll maps and hardcoded UTC hours break backtests

Two silent data bugs recur in intraday futures research.

First, hardcoding UTC session hours (such as `23:00 UTC` for CME Globex open or `14:30 UTC` for US equity open) drifts by one hour across March and November daylight saving transitions. Worse, the United States and Europe change clocks on different Sundays, creating 20 sessions per year (in 2026) where London/New York overlap windows shift relative to one another. `session_bounds` and `globex_trade_date` resolve every boundary through `zoneinfo.ZoneInfo("America/New_York")` and flag US/EU mismatch days and CME early closes explicitly.

![2026 CME Globex clock and US/EU DST mismatch weeks](dst_mismatch.png)

Second, rolling on the *same* day that the next contract's daily volume surpasses the front contract introduces intraday lookahead: at `09:30`, end-of-day volume is unknown. `select_roll_schedule` avoids this by enforcing a forward-only, next-session handoff: when contract $c_{k+1}$ beats $c_k$ for `confirm_days` consecutive Globex trade dates, the active contract switches at the opening bar of the *following* session.

## 2. Three adjustment modes and their exact invariants

Let contract $c_k$ close at $P_{\text{old}}$ on the final bar before a roll, and let the incoming contract $c_{k+1}$ trade at synchronous reference price $P_{\text{new}}$ (or its opening bar if no overlapping timestamp exists). Define the roll gap $\Delta_k = P_{\text{new}} - P_{\text{old}}$ and roll ratio $\rho_k = P_{\text{new}} / P_{\text{old}}$.

1. **Unadjusted:** prices remain untouched. Every historical bar reflects the actual traded price, so absolute price levels and exchange tick grids are exact, while every roll inserts a non-tradable jump $\Delta_k$ into bar-to-bar differences.
2. **Back-adjusted (Panama additive):** every historical bar prior to roll $k$ shifts by $+\Delta_k$, keeping the most recent contract at exact live market prices. Point differences $P_t - P_{t-1}$ and fixed-tick stops are preserved exactly across every roll, at the cost of altering the price denominator $P_{t-1}$ (which shifts percentage returns and can even push deep historical prices negative under sustained contango).
3. **Ratio-adjusted (multiplicative):** every historical bar prior to roll $k$ multiplies by $\rho_k$, keeping the most recent contract at live market prices. Percentage returns $P_t / P_{t-1} - 1$ and log-volatility are preserved exactly and prices remain strictly positive, at the cost of distorting historical tick sizes and fixed-dollar stop distances.

![Roll adjustment distortion comparison](roll_distortion.png)

No single continuous series preserves both dollar PnL and percentage returns simultaneously. The practical rule is straightforward: compute percentage-return signals and realized volatility on ratio-adjusted (or explicit single-contract) series, compute dollar/tick PnL on back-adjusted (or per-contract) fills, and never evaluate breakout indicators across unadjusted roll gaps.

## 3. Limitations

- `cme_early_close_dates` implements the standard recurring CME US equity-index holiday early-close schedule; unscheduled exchange halts or product-specific holiday exceptions (such as energy vs. metals differences) should be supplied explicitly.
- Single-day volume spikes can briefly invert front/next volume on thin products; setting `confirm_days=2` prevents premature rolls on noisy volume crossings.

## References

- Carver, R. 2015. *Systematic Trading: A Unique New Method for Designing Trading and Investing Systems*. Petersfield: Harriman House.
- CME Group. Globex Trading Hours and Holiday Schedule Specifications. https://www.cmegroup.com
- Pelletier, R. 1983. "Adjusting Futures Data for Continuous Analysis." *Technical Analysis of Stocks & Commodities*.
