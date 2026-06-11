"""Send pre-match report via Gmail SMTP.

Requires a Gmail App Password (2FA must be enabled on the account):
https://myaccount.google.com/apppasswords
"""
from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


def send(subject: str, body_text: str, to_email: str | None = None) -> None:
    user = os.environ["GMAIL_USER"]
    pw = os.environ["GMAIL_APP_PASSWORD"]
    to_addr = to_email or os.environ.get("REPORT_TO_EMAIL", user)

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = to_addr

    msg.attach(MIMEText(body_text, "plain", "utf-8"))
    # Simple HTML wrapper preserves whitespace formatting in Gmail web UI.
    html = f"<pre style='font-family:monospace;font-size:13px'>{body_text}</pre>"
    msg.attach(MIMEText(html, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
        s.login(user, pw)
        s.sendmail(user, [to_addr], msg.as_string())
