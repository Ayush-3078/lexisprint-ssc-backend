from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

from django.conf import settings
from django.core.mail import EmailMultiAlternatives
from rest_framework.exceptions import APIException

logger = logging.getLogger(__name__)


class EmailDeliveryFailed(APIException):
    status_code = 502
    default_detail = "Could not deliver verification email right now. Please try again shortly."
    default_code = "email_delivery_failed"


def send_transactional_email(
    *,
    to_email: str,
    to_name: str = "",
    subject: str,
    text_content: str,
    html_content: str,
) -> str:
    """Send themed email via Brevo HTTP v3 API when configured, else local dev fallback.

    Returns "brevo" or "dev_console".
    """
    api_key = getattr(settings, "BREVO_API_KEY", "").strip()
    sender_email = getattr(settings, "BREVO_SENDER_EMAIL", "").strip()
    sender_name = getattr(settings, "BREVO_SENDER_NAME", "LexiSprint").strip() or "LexiSprint"
    is_local_e2e_mailbox = bool(
        settings.DEBUG and to_email.strip().lower().endswith("@e2e.lexisprint.local")
    )
    brevo_configured = bool(
        not is_local_e2e_mailbox
        and getattr(settings, "BREVO_CONFIGURED", False)
        and api_key
        and sender_email
    )

    if brevo_configured:
        api_url = getattr(settings, "BREVO_API_URL", "https://api.brevo.com/v3/smtp/email").strip()
        payload = {
            "sender": {"name": sender_name, "email": sender_email},
            "to": [{"email": to_email, "name": (to_name or to_email.split("@")[0]).strip()}],
            "subject": subject,
            "htmlContent": html_content,
            "textContent": text_content,
        }
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "accept": "application/json",
                "content-type": "application/json",
                "api-key": api_key,
                "user-agent": "LexiSprint/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp_status = getattr(resp, "status", 201)
                if resp_status < 200 or resp_status >= 300:
                    raise EmailDeliveryFailed()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            logger.error("Brevo HTTP error %s sending to %s: %s", exc.code, to_email, err_body)
            raise EmailDeliveryFailed() from exc
        except urllib.error.URLError as exc:
            logger.error("Brevo network error sending to %s: %s", to_email, exc.reason)
            raise EmailDeliveryFailed() from exc
        return "brevo"

    msg = EmailMultiAlternatives(
        subject=subject,
        body=text_content,
        from_email=settings.DEFAULT_FROM_EMAIL,
        to=[to_email],
    )
    msg.attach_alternative(html_content, "text/html")
    msg.send(fail_silently=False)
    return "dev_console"
