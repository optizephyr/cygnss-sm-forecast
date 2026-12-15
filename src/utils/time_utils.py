"""Unified UTC calendar axis, causal sample indexing, validation isolation, and leap-day DOY mapping.

Strictly follows 《实验规范与变量约定_v2.md》（v2.2 最终冻结版）.
"""

from __future__ import annotations

import calendar
import math
from dataclasses import dataclass
from datetime import date, timedelta

from configs.constants import (
    CYGNSS_CALIB_END,
    DATE_END,
    DATE_START,
    ERA5_LATENCY_DAYS,
    HIST_LEN,
    HIST_LEN_SWEEP,
    NWP_FUT_MAX_STEP_H,
    NWP_HIST_MAX_STEP_H,
    NWP_INIT_UTC_HOUR,
    SAT_MAX_AGE_DAYS,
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


def val_isolated_start_date(
    hist_len: int = HIST_LEN,
    max_age_days: int = SAT_MAX_AGE_DAYS,
    calib_end: str | date = CYGNSS_CALIB_END,
) -> date:
    """Earliest validation ref_date whose hist window & forward-fill use zero obs <= calib_end.

    For ref_date t_0, hist_dates[0] = t_0 - (hist_len - 1), and causal forward-fill can reach back
    `max_age_days` before hist_dates[0]. Requiring (t_0 - (hist_len - 1) - max_age_days) >= calib_end + 1
    yields t_0 >= calib_end + hist_len + max_age_days:
      - hist_len=7,  max_age=7  -> 2023-11-29
      - hist_len=14, max_age=7  -> 2023-12-06
      - hist_len=30, max_age=7  -> 2023-12-22
      - hist_len=30, max_age=14 -> 2023-12-29
    """
    return parse_date(calib_end) + timedelta(days=hist_len + max_age_days)


@dataclass(frozen=True)
class SampleDates:
    """Exact causal date bundle keyed by reference observation day t_0."""

    ref_date: date
    hist_dates: tuple[date, ...]
    target_dates: tuple[date, ...]
    bg_date: date
    nwp_hist_init_date: date
    nwp_fut_init_date: date
    nwp_init_utc_hour: int = NWP_INIT_UTC_HOUR
    nwp_hist_max_step_h: int = NWP_HIST_MAX_STEP_H
    nwp_fut_max_step_h: int = NWP_FUT_MAX_STEP_H


def build_sample_dates(
    ref_date: str | date,
    hist_len: int = HIST_LEN,
    max_lead: int = 7,
    latency_days: int = ERA5_LATENCY_DAYS,
    nwp_init_utc_hour: int = NWP_INIT_UTC_HOUR,
) -> SampleDates:
    """Construct strictly causal date slices for a single ref_date (t_0)."""
    if nwp_init_utc_hour not in (0, 12):
        raise ValueError(f"Unsupported nwp_init_utc_hour={nwp_init_utc_hour}; expected 0 or 12.")
    t0 = parse_date(ref_date)
    hist_dates = tuple(t0 - timedelta(days=hist_len - 1 - i) for i in range(hist_len))
    target_dates = tuple(t0 + timedelta(days=lead) for lead in range(1, max_lead + 1))
    bg_date = t0 - timedelta(days=latency_days)

    offset_h = 24 - nwp_init_utc_hour
    nwp_fut_init_date = t0
    nwp_hist_init_date = t0 - timedelta(days=latency_days)
    nwp_fut_max_step_h = offset_h + 24 * max_lead
    nwp_hist_max_step_h = offset_h + 24 * latency_days

    return SampleDates(
        ref_date=t0,
        hist_dates=hist_dates,
        target_dates=target_dates,
        bg_date=bg_date,
        nwp_hist_init_date=nwp_hist_init_date,
        nwp_fut_init_date=nwp_fut_init_date,
        nwp_init_utc_hour=nwp_init_utc_hour,
        nwp_hist_max_step_h=nwp_hist_max_step_h,
        nwp_fut_max_step_h=nwp_fut_max_step_h,
    )


def build_valid_ref_dates(
    split: str,
    max_lead: int,
    hist_len: int = HIST_LEN,
    exclude_outage_ranges: tuple[tuple[str, str], ...] = (),
    min_ref_date: str | date | None = None,
) -> list[date]:
    """Generate valid ref_date list respecting split boundaries, causal lookback, and outages.

    Outage exclusion threshold is `overlap_days >= min(hist_len, 8)` so that:
      - hist_len=7 excludes 7/7-day full-outage windows (train 7d: 1,744; 10d: 1,741)
      - hist_len=14 excludes >=8d overlaps (train 7d: 1,727; 10d: 1,724)
      - hist_len=30 excludes >=8d overlaps (train 7d: 1,679; 10d: 1,676)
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
    min_dt = parse_date(min_ref_date) if min_ref_date is not None else None

    parsed_outages = [(parse_date(s), parse_date(e)) for s, e in exclude_outage_ranges]
    outage_thresh = min(hist_len, 8)
    valid: list[date] = []

    for t0 in date_range(split_start, split_end):
        if min_dt is not None and t0 < min_dt:
            continue
        hist_start = t0 - timedelta(days=hist_len - 1)
        last_target = t0 + timedelta(days=max_lead)

        if split == "train" and hist_start < split_start:
            continue
        if hist_start < global_start:
            continue
        if last_target > split_end:
            continue

        skip = False
        for out_s, out_e in parsed_outages:
            overlap_s = max(hist_start, out_s)
            overlap_e = min(t0, out_e)
            if (overlap_e - overlap_s).days + 1 >= outage_thresh:
                skip = True
                break
        if not skip:
            valid.append(t0)

    return valid


def build_common_window_ref_dates(
    split: str,
    max_lead: int,
    hist_lens: tuple[int, ...] = HIST_LEN_SWEEP,
    exclude_outage_ranges: tuple[tuple[str, str], ...] = (),
    min_ref_date: str | date | None = None,
) -> list[date]:
    """Return exact sorted intersection of valid ref_dates across multiple history window lengths.

    Note: Under `overlap_days >= min(hist_len, 8)` with SMAP outages, this intersection is strictly
    smaller than the 30-day window alone (7d: 1,677 vs 1,679; 10d: 1,674 vs 1,676) because dates
    covering exactly the first 7 days of an outage are dropped by hist_len=7 but kept by hist_len=30.
    """
    if not hist_lens:
        raise ValueError("hist_lens must be non-empty")
    sets = [
        set(
            build_valid_ref_dates(
                split=split,
                max_lead=max_lead,
                hist_len=hl,
                exclude_outage_ranges=exclude_outage_ranges,
                min_ref_date=min_ref_date,
            )
        )
        for hl in hist_lens
    ]
    return sorted(set.intersection(*sets))
