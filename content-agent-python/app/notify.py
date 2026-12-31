"""
notify.py - send emails (the human-in-the-loop step and alerts).

The agent never posts to LinkedIn itself. It emails you a draft and you
decide. That is "human-in-the-loop" and it is a deliberate safety choice.

Two notifiers with the same .send() method:
  SmtpNotifier    - real email (Gmail needs an App Password, not your login password)
  ConsoleNotifier - prints and saves to data/outbox/ (dry runs, tests, no SMTP set up)
"""
from __future__ import annotations

import logging
import smtplib
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)


class Notifier(Protocol):
    def send(self, subject: str, body: str) -> None: ...


class SmtpNotifier:
    def __init__(self, host: str, port: int, user: str, password: str, to: str):
        self.host, self.port, self.user, self.password, self.to = host, port, user, password, to

    def send(self, subject: str, body: str) -> None:
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, self.user, self.to
        msg.set_content(body)
        with smtplib.SMTP(self.host, self.port, timeout=30) as smtp:
            smtp.starttls()
            smtp.login(self.user, self.password)
            smtp.send_message(msg)
        log.info("email sent: %s", subject)


class ConsoleNotifier:
    def __init__(self, outbox: str = "data/outbox"):
        self.outbox = Path(outbox)
        self.sent: list[tuple[str, str]] = []

    def send(self, subject: str, body: str) -> None:
        self.sent.append((subject, body))
        self.outbox.mkdir(parents=True, exist_ok=True)
        path = self.outbox / f"{datetime.now():%Y%m%d-%H%M%S}.txt"
        path.write_text(f"Subject: {subject}\n\n{body}", encoding="utf-8")
        print(f"\n===== EMAIL: {subject} =====\n{body}\n===== saved to {path} =====\n")


def get_notifier(settings, dry_run: bool = False) -> Notifier:
    if dry_run or not (settings.smtp_user and settings.smtp_password and settings.email_to):
        if not dry_run:
            log.warning("SMTP not configured: emails go to data/outbox/ instead")
        return ConsoleNotifier()
    return SmtpNotifier(settings.smtp_host, settings.smtp_port, settings.smtp_user,
                        settings.smtp_password, settings.email_to)
