"""Unified UTC calendar axis, causal sample indexing, and leap-day DOY mapping.

Strictly follows 《实验规范与变量约定_v2.md》 Section 二.
"""

from __future__ import annotations

import calendar
import math
from dataclasses import dataclass
from datetime import date, timedelta

from configs.constants import (
    DATE_END,
    DATE_START,
    ERA5_LATENCY_DAYS,
    HIST_LEN,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
)


def parse_date(d: str | date) -> date:
    if isinstance(d, date):
        return d
    return date.fromisoformat(d)


def date_range(start: str | date, end: str | date) -> list[date]:
    """Inclusive daily UTC date range [start, end]."""
    d0 = parse_date(start)
    d1 = parse_date(end)
    if d1 < d0:
        raise ValueError(f"end ({d1}) < start ({d0})")
    n_days = (d1 - d0).days + 1
    return [d0 + timedelta(days=i) for i in range(n_days)]


def doy_clim_idx(d: str | date) -> int:
    """Map calendar date to 0..364 climatology index.

    - Non-leap year: DOY 1..365 -> 0..364
    - Leap year: Feb 29 (DOY 60) -> Feb 28 index 58; Mar 1..Dec 31 (DOY 61..366) -> 59..364
    """
    dt = parse_date(d)
    doy = dt.timetuple().tm_yday
    if calendar.isleap(dt.year):
        if doy == 60:
            return 58
        if doy > 60:
            return doy - 2
    return doy - 1


def doy_sin_cos(d: str | date) -> tuple[float, float]:
    """Cyclic seasonal encoding (doy_sin, doy_cos)."""
    dt = parse_date(d)
    doy = dt.timetuple().tm_yday
    days_in_year = 366 if calendar.isleap(dt.year) else 365
    angle = 2.0 * math.pi * doy / days_in_year
    return math.sin(angle), math.cos(angle)


@dataclass(frozen=True)
class SampleDates:
    """Exact causal date bundle keyed by reference observation day t_0."""

    ref_date: date
    hist_dates: tuple[date, ...]
    target_dates: tuple[date, ...]
    bg_date: date
    nwp_hist_init_date: date
    nwp_fut_init_date: date


def build_sample_dates(
    ref_date: str | date,
    hist_len: int = HIST_LEN,
    max_lead: int = 7,
    latency_days: int = ERA5_LATENCY_DAYS,
) -> SampleDates:
    """Construct strictly causal date slices for a single ref_date (t_0)."""
    t0 = parse_date(ref_date)
    hist_dates = tuple(t0 - timedelta(days=hist_len - 1 - i) for i in range(hist_len))
    target_dates = tuple(t0 + timedelta(days=lead) for lead in range(1, max_lead + 1))
    bg_date = t0 - timedelta(days=latency_days)
    nwp_hist_init_date = t0 - timedelta(days=latency_days - 1)  # (t_0 - 4) 00:00 UTC -> leads 1..5
    nwp_fut_init_date = t0 + timedelta(days=1)  # (t_0 + 1) 00:00 UTC -> leads 1..10
    return SampleDates(
        ref_date=t0,
        hist_dates=hist_dates,
        target_dates=target_dates,
        bg_date=bg_date,
        nwp_hist_init_date=nwp_hist_init_date,
        nwp_fut_init_date=nwp_fut_init_date,
    )


def build_valid_ref_dates(
    split: str,
    max_lead: int,
    hist_len: int = HIST_LEN,
    exclude_outage_ranges: tuple[tuple[str, str], ...] = (),
) -> list[date]:
    """Generate valid ref_date list respecting split boundaries and causal lookback rules.

    - train: hist_dates[0] >= TRAIN_START AND ref_date + max_lead <= TRAIN_END
    - val / test: ref_date >= split_start (causal lookback allowed) AND ref_date + max_lead <= split_end
    - Optional outage filter removes ref_dates whose hist window falls completely inside an outage > 7d.
    """
    bounds = {
        "train": (parse_date(TRAIN_START), parse_date(TRAIN_END)),
        "val": (parse_date(VAL_START), parse_date(VAL_END)),
        "test": (parse_date(TEST_START), parse_date(TEST_END)),
        "all": (parse_date(DATE_START), parse_date(DATE_END)),
    }
    if split not in bounds:
        raise ValueError(f"Unknown split {split!r}; expected one of {tuple(bounds)}")

    split_start, split_end = bounds[split]
    global_start = parse_date(DATE_START)

    parsed_outages = [(parse_date(s), parse_date(e)) for s, e in exclude_outage_ranges]
    valid: list[date] = []

    for t0 in date_range(split_start, split_end):
        hist_start = t0 - timedelta(days=hist_len - 1)
        last_target = t0 + timedelta(days=max_lead)

        if split == "train" and hist_start < split_start:
            continue
        if hist_start < global_start:
            continue
        if last_target > split_end:
            continue

        # Exclude sample if >7 consecutive days inside hist window overlap a known long outage
        skip = False
        for out_s, out_e in parsed_outages:
            overlap_s = max(hist_start, out_s)
            overlap_e = min(t0, out_e)
            if (overlap_e - overlap_s).days + 1 > 7:
                skip = True
                break
        if not skip:
            valid.append(t0)

    return valid
