"""Dosya adindan kayit baslangic zamanini cikarma."""

from __future__ import annotations

import datetime
import os
import re

MIN_YEAR = 1990
MAX_YEAR = 2100

# Sirasi onemli: en spesifik kalip once denenir.
_PATTERNS: list[re.Pattern[str]] = [
    # 2026-07-23_10-00-00 / 2026.07.23 10:00:00 / 2026_07_23T100000
    re.compile(
        r"(?P<Y>\d{4})[-_.](?P<m>\d{2})[-_.](?P<d>\d{2})"
        r"[ _T-]+(?P<H>\d{2})[-_.:]?(?P<M>\d{2})[-_.:]?(?P<S>\d{2})"
    ),
    # 20260723_100000 / 20260723-100000
    re.compile(r"(?<!\d)(?P<Y>\d{4})(?P<m>\d{2})(?P<d>\d{2})[-_. T](?P<H>\d{2})[-_.:]?(?P<M>\d{2})[-_.:]?(?P<S>\d{2})(?!\d)"),
    # 20260723100000
    re.compile(r"(?<!\d)(?P<Y>\d{4})(?P<m>\d{2})(?P<d>\d{2})(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})(?!\d)"),
    # 2026-07-23_1000 (saniyesiz)
    re.compile(r"(?P<Y>\d{4})[-_.](?P<m>\d{2})[-_.](?P<d>\d{2})[ _T-]+(?P<H>\d{2})[-_.:]?(?P<M>\d{2})(?!\d)"),
    # 20260723 (yalnizca tarih)
    re.compile(r"(?<!\d)(?P<Y>\d{4})(?P<m>\d{2})(?P<d>\d{2})(?!\d)"),
    # 2026-07-23 (yalnizca tarih)
    re.compile(r"(?<!\d)(?P<Y>\d{4})[-_.](?P<m>\d{2})[-_.](?P<d>\d{2})(?!\d)"),
]


def _build(match: re.Match[str]) -> datetime.datetime | None:
    groups = match.groupdict()
    try:
        year = int(groups["Y"])
        if not MIN_YEAR <= year <= MAX_YEAR:
            return None
        return datetime.datetime(
            year,
            int(groups["m"]),
            int(groups["d"]),
            int(groups.get("H") or 0),
            int(groups.get("M") or 0),
            int(groups.get("S") or 0),
        )
    except (TypeError, ValueError):
        return None


def guess_start_time(path: str) -> datetime.datetime | None:
    """Dosya adindaki tarih/saat kalibini cozumler, bulamazsa None doner."""
    stem = os.path.splitext(os.path.basename(path))[0]
    for pattern in _PATTERNS:
        for match in pattern.finditer(stem):
            result = _build(match)
            if result is not None:
                return result
    return None


def fallback_start_time(path: str) -> datetime.datetime:
    """Dosya adindan okunamazsa dosyanin degistirilme zamanini kullanir."""
    guess = guess_start_time(path)
    if guess is not None:
        return guess
    try:
        return datetime.datetime.fromtimestamp(os.path.getmtime(path)).replace(microsecond=0)
    except OSError:
        return datetime.datetime.now().replace(microsecond=0)
