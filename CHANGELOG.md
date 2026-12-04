# Changelog

All notable changes to rollstitch are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[SemVer](https://semver.org/).

## [1.0.0] - 2026-12-03

Initial public release.

- `session_bounds`, `globex_trade_date`, `cme_early_close_dates`, and
  `tag_sessions` with DST-safe `America/New_York` rollover arithmetic and
  US/EU DST mismatch flagging.
- `select_roll_schedule` (strictly causal next-session forward-only roll on
  volume or open interest) and `stitch_continuous` (`unadjusted`,
  `back_adjusted`, `ratio_adjusted`).
- `synthetic_futures_chain`, `measure_roll_distortion`, and `rollstitch` CLI
  (`calendar`, `stitch`, `audit`).

[1.0.0]: https://github.com/hontie/rollstitch/releases/tag/v1.0.0
