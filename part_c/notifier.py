"""
PortGuard AI - Phần C: Bot gửi cảnh báo tự động qua Webhook (Telegram / Microsoft Teams / Generic).
Hỗ trợ gửi thật khi cung cấp token/URL, hoặc chế độ Demo Preview khi chạy thử không cần token.
"""

from datetime import datetime
from typing import Any, Dict, Optional
import requests


def build_alert_message(record: Dict[str, Any]) -> str:
    code = record.get("container_code", "UNKNOWN")
    sev = record.get("severity", "LOW")
    ratio = record.get("damage_ratio_pct", 0.0)
    dmgs = ", ".join(record.get("damage_types", [])) or "None"
    face = str(record.get("face", "unknown")).upper()
    iso_status = "VALID" if (record.get("check_digit_valid") and record.get("equipment_category_valid")) else "ALERT (ISO 6346)"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"[PortGuard AI - Smart Gate Alert]\n"
        f"- Time: {ts}\n"
        f"- Container: {code} ({iso_status})\n"
        f"- Face: {face} | Damage: {dmgs}\n"
        f"- Damage Ratio R: {ratio:.3f}% | Severity: {sev}"
    )


def send_webhook_alert(
    record: Dict[str, Any],
    webhook_url: Optional[str] = None,
    telegram_bot_token: Optional[str] = None,
    telegram_chat_id: Optional[str] = None,
) -> Dict[str, Any]:
    msg = build_alert_message(record)

    # 1. Telegram Bot API
    if telegram_bot_token and telegram_chat_id:
        url = f"https://api.telegram.org/bot{telegram_bot_token.strip()}/sendMessage"
        resp = requests.post(url, json={"chat_id": telegram_chat_id.strip(), "text": msg}, timeout=8)
        return {"channel": "telegram", "sent": resp.ok, "status_code": resp.status_code, "message": msg}

    # 2. Microsoft Teams / Generic JSON Webhook
    if webhook_url and webhook_url.strip():
        resp = requests.post(webhook_url.strip(), json={"text": msg, "payload": record}, timeout=8)
        return {"channel": "webhook", "sent": resp.ok, "status_code": resp.status_code, "message": msg}

    # 3. Demo Preview mode (khi chưa nhập token/URL)
    return {
        "channel": "demo_preview",
        "sent": True,
        "status_code": 200,
        "message": msg,
        "note": "Demo mode: nhập Telegram Bot Token + Chat ID hoặc Webhook URL để gửi thật.",
    }
