"""DST-safe futures session calendars and causal continuous contract stitching."""

from rollstitch.calendar import (
    cme_early_close_dates,
    globex_trade_date,
    session_bounds,
    tag_sessions,
)
from rollstitch.distortion import measure_roll_distortion, synthetic_futures_chain
from rollstitch.stitch import (
    AdjustMethod,
    RollEvent,
    RollRule,
    StitchResult,
    select_roll_schedule,
    stitch_continuous,
)

__all__ = [
    "AdjustMethod",
    "RollEvent",
    "RollRule",
    "StitchResult",
    "__version__",
    "cme_early_close_dates",
    "globex_trade_date",
    "measure_roll_distortion",
    "select_roll_schedule",
    "session_bounds",
    "stitch_continuous",
    "synthetic_futures_chain",
    "tag_sessions",
]

__version__ = "1.0.0"
