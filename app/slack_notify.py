"""Send messages to Slack using SLACK_BOT_TOKEN and SLACK_CHANNEL_ID."""
from pyprojroot import here

root_dir = here()

import logging
import httpx

from app.config import SLACK_BOT_TOKEN, SLACK_CHANNEL_ID

log = logging.getLogger("app.slack_notify")

SLACK_POST_MESSAGE_URL = "https://slack.com/api/chat.postMessage"


def send_slack_message(text: str) -> bool:
    """Post a message to the configured Slack channel. Returns True if sent successfully."""
    if not SLACK_BOT_TOKEN or not SLACK_CHANNEL_ID:
        log.debug("Slack not configured (missing SLACK_BOT_TOKEN or SLACK_CHANNEL_ID)")
        return False
    try:
        with httpx.Client(timeout=10) as client:
            resp = client.post(
                SLACK_POST_MESSAGE_URL,
                headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}", "Content-Type": "application/json"},
                json={"channel": SLACK_CHANNEL_ID, "text": text},
            )
        if not resp.is_success:
            log.warning("Slack API error: %s %s", resp.status_code, resp.text[:200])
            return False
        data = resp.json()
        if not data.get("ok"):
            log.warning("Slack API not ok: %s", data)
            return False
        log.info("Slack message sent to channel %s", SLACK_CHANNEL_ID)
        return True
    except Exception as e:
        log.exception("Slack send failed: %s", e)
        return False
