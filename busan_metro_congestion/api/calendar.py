"""운행일 달력 (`data/reference/calendar_master.parquet`) 조회."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from busan_metro_congestion.api.errors import ApiError
from busan_metro_congestion.api.schemas import CalendarDay
from busan_metro_congestion.config import REFERENCE_DATA_DIR
from busan_metro_congestion.preprocess.gap_safe import add_day_type

CALENDAR_MASTER_PATH = REFERENCE_DATA_DIR / "calendar_master.parquet"
MAX_CALENDAR_SPAN_DAYS = 92

DAY_TYPE_LABELS = {0: "weekday", 1: "saturday", 2: "sunday_holiday"}
DAY_TYPE_CODES = {label: code for code, label in DAY_TYPE_LABELS.items()}


def validate_calendar_span(date_from: dt.date, date_to: dt.date) -> None:
    """`date_from` <= `date_to`이고 기간이 `MAX_CALENDAR_SPAN_DAYS`일 이내인지 확인한다."""
    span = (date_to - date_from).days
    if span < 0 or span >= MAX_CALENDAR_SPAN_DAYS:
        raise ApiError(
            422,
            "INVALID_DATE_RANGE",
            "date_to는 date_from 이후여야 하며 조회 기간은 "
            f"최대 {MAX_CALENDAR_SPAN_DAYS}일입니다.",
        )


class CalendarRepository:
    """요일 유형은 학습 프로파일과 같은 `gap_safe.add_day_type()` 규칙으로 산출한다."""

    def __init__(self, path: Path = CALENDAR_MASTER_PATH) -> None:
        df = add_day_type(
            pl.read_parquet(path, columns=["date", "is_weekend", "is_holiday"])
        ).sort("date")
        self._by_date = {
            row["date"]: CalendarDay(
                date=row["date"],
                weekday=int(row["weekday_num"]),
                is_weekend=bool(row["is_weekend"]),
                is_holiday=bool(row["is_holiday"]),
                day_type=DAY_TYPE_LABELS[int(row["day_type"])],
            )
            for row in df.iter_rows(named=True)
        }

    def get(self, date: dt.date) -> CalendarDay:
        """달력 마스터 범위 밖 날짜는 요일만으로 유형을 정하고 공휴일 여부를 null로 둔다."""
        found = self._by_date.get(date)
        if found is not None:
            return found
        weekday = date.isoweekday()
        return CalendarDay(
            date=date,
            weekday=weekday,
            is_weekend=weekday >= 6,
            is_holiday=None,
            day_type=DAY_TYPE_LABELS[2 if weekday == 7 else 1 if weekday == 6 else 0],
        )

    def between(self, date_from: dt.date, date_to: dt.date) -> list[CalendarDay]:
        days = (date_to - date_from).days
        return [
            self._by_date[d]
            for d in (date_from + dt.timedelta(days=i) for i in range(days + 1))
            if d in self._by_date
        ]
