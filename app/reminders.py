"""Check calendar events that have started and send Slack reminders."""
from pyprojroot import here

root_dir = here()

import logging
from datetime import datetime, timezone

from app.memory.sql import get_events_due_for_reminder, mark_reminder_sent
from app.slack_notify import send_slack_message
from app.timezone_utils import format_utc_iso_to_local

log = logging.getLogger("app.reminders")


async def check_and_send_reminders() -> int:
    """
    Find calendar events that have started and reminder_sent_at is null.
    Send a Slack message for each and mark as sent. Returns number of reminders sent.
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    events = await get_events_due_for_reminder(now)
    sent = 0
    for ev in events:
        title = ev.get("title") or "Event"
        start_at_raw = ev.get("start_at") or ""
        start_at_ist = format_utc_iso_to_local(start_at_raw)
        desc = ev.get("description") or ""
        text = f"📅 **Reminder: {title}** has started ({start_at_ist})."
        if desc:
            text += f" _{desc[:100]}_"
        if send_slack_message(text):
            await mark_reminder_sent(ev["id"])
            sent += 1
            log.info("Reminder sent for event id=%s title=%s", ev["id"], title)
        else:
            log.warning("Slack send failed for event id=%s", ev["id"])
    return sent
