"""Default timezone (IST) helpers: today's range in UTC, format times for display."""
from pyprojroot import here

root_dir = here()

from datetime import datetime, time, timezone

from app.config import DEFAULT_TIMEZONE


def _get_tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(DEFAULT_TIMEZONE)
    except Exception:
        return timezone.utc


def now_in_default_tz() -> datetime:
    """Current time in the default timezone (e.g. IST)."""
    return datetime.now(_get_tz())


def today_range_utc() -> tuple[datetime, datetime]:
    """
    Start and end of "today" in the default timezone, as naive UTC datetimes
    (for DB comparison; calendar events are stored in UTC).
    """
    tz = _get_tz()
    now = datetime.now(tz)
    today = now.date()
    start_local = datetime.combine(today, time.min).replace(tzinfo=tz)
    end_local = datetime.combine(today, time.max).replace(tzinfo=tz)
    start_utc = start_local.astimezone(timezone.utc).replace(tzinfo=None)
    end_utc = end_local.astimezone(timezone.utc).replace(tzinfo=None)
    return start_utc, end_utc


def format_utc_iso_to_local(iso_string: str, fmt: str = "%Y-%m-%d %I:%M %p IST") -> str:
    """
    Parse an ISO datetime string (naive UTC), convert to default timezone, format for display.
    e.g. "2026-03-01T15:40:34" -> "2026-03-01 09:10 PM IST" (if IST is +5:30).
    """
    if not iso_string or not iso_string.strip():
        return iso_string or ""
    try:
        s = iso_string.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local = dt.astimezone(_get_tz())
        return local.strftime(fmt)
    except (ValueError, TypeError):
        return iso_string
