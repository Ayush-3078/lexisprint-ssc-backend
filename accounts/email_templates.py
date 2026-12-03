from __future__ import annotations

import html


def _wrap_themed_shell(*, badge_text: str, heading: str, body_html: str) -> str:
    """Wrap email content in LexiSprint's Midnight Ink & Saffron responsive email shell."""
    safe_badge = html.escape(badge_text)
    safe_heading = html.escape(heading)
    return f"""<!doctype html>
<html lang="en">
  <body style="margin:0;padding:0;background-color:#FBF7F0;font-family:'Plus Jakarta Sans',Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#121826;">
    <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#FBF7F0;padding:32px 16px;">
      <tr>
        <td align="center">
          <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:540px;background-color:#FFFFFF;border:1px solid #DED5C5;border-radius:24px;overflow:hidden;box-shadow:0 16px 40px -16px rgba(18,24,38,0.14);">
            <!-- Midnight Ink Header -->
            <tr>
              <td style="background-color:#0B0F1A;padding:24px 28px;border-bottom:3px solid #FFB020;">
                <table role="presentation" width="100%" cellspacing="0" cellpadding="0">
                  <tr>
                    <td style="vertical-align:middle;">
                      <span style="display:inline-block;background-color:#FFB020;color:#0B0F1A;font-weight:900;font-size:15px;line-height:32px;width:32px;height:32px;text-align:center;border-radius:9px;vertical-align:middle;">&#9889;</span>
                      <span style="display:inline-block;margin-left:10px;font-family:Georgia,Cambria,serif;font-size:21px;font-weight:700;color:#F4F1EA;letter-spacing:-0.02em;vertical-align:middle;">LexiSprint</span>
                    </td>
                    <td align="right" style="vertical-align:middle;">
                      <span style="display:inline-block;background-color:#1B243B;color:#FFB020;border:1px solid #26324D;border-radius:999px;padding:4px 11px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:11px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;">{safe_badge}</span>
                    </td>
                  </tr>
                </table>
              </td>
            </tr>
            <!-- Main Content -->
            <tr>
              <td style="padding:28px;">
                <h1 style="margin:0 0 12px 0;font-family:Georgia,Cambria,serif;font-size:24px;line-height:1.25;font-weight:700;color:#121826;">{safe_heading}</h1>
                {body_html}
              </td>
            </tr>
            <!-- Warm Paper Footer -->
            <tr>
              <td style="background-color:#F3EDE2;padding:16px 28px;border-top:1px solid #DED5C5;font-size:12px;line-height:1.5;color:#4B566B;">
                Active recall &amp; spaced repetition vocabulary builder · Sent securely via LexiSprint
              </td>
            </tr>
          </table>
        </td>
      </tr>
    </table>
  </body>
</html>"""


def render_otp_email(
    *,
    code: str,
    recipient_email: str,
    name: str = "",
    expires_minutes: int = 10,
) -> tuple[str, str, str]:
    """Return (subject, text_body, html_body) for the 6-digit verification code email."""
    clean_name = name.strip()
    greeting_plain = f"Hi {clean_name}," if clean_name else "Hi there,"
    greeting_html = html.escape(greeting_plain)
    safe_email = html.escape(recipient_email)
    safe_code = html.escape(code)
    spaced_code = " ".join(safe_code)

    subject = f"{code} is your LexiSprint verification code"
    text_body = (
        f"{greeting_plain}\n\n"
        f"Your 6-digit email verification code for LexiSprint ({recipient_email}) is: {code}\n\n"
        f"This code expires in {expires_minutes} minutes. Enter it to verify your email, "
        f"then create and confirm your password.\n\n"
        "If you did not request this code, you can safely ignore this message."
    )
    body_html = (
        f'<p style="margin:0 0 14px 0;font-size:15px;line-height:1.6;color:#121826;">{greeting_html}</p>'
        f'<p style="margin:0 0 20px 0;font-size:14px;line-height:1.6;color:#4B566B;">'
        f'Enter this 6-digit code in LexiSprint to verify <strong style="color:#121826;">{safe_email}</strong> before setting your password:</p>'
        f'<div style="background-color:#FBF7F0;border:2px solid #FFB020;border-radius:16px;padding:18px 20px;text-align:center;margin:0 0 20px 0;">'
        f'<div style="font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:32px;font-weight:800;letter-spacing:0.22em;color:#121826;">{spaced_code}</div>'
        f'<div style="margin-top:8px;font-size:12px;font-weight:600;color:#8F4E00;">Expires in {expires_minutes} minutes</div>'
        f"</div>"
        f'<p style="margin:0;font-size:12px;line-height:1.6;color:#4B566B;">'
        f"Didn&apos;t try to create a LexiSprint account? You can safely ignore this email."
        f"</p>"
    )
    return subject, text_body, _wrap_themed_shell(
        badge_text="Verify Email",
        heading="Verify your email address",
        body_html=body_html,
    )


def render_welcome_email(*, name: str, recipient_email: str) -> tuple[str, str, str]:
    """Return (subject, text_body, html_body) after verified registration succeeds."""
    clean_name = name.strip() or recipient_email.split("@")[0]
    greeting_plain = f"Welcome to LexiSprint, {clean_name}!"
    safe_name = html.escape(clean_name)
    safe_email = html.escape(recipient_email)

    subject = "Your LexiSprint account is verified and ready"
    text_body = (
        f"{greeting_plain}\n\n"
        f"Your email ({recipient_email}) is verified. Sign in to set your learning goals, "
        "pick your priority tracks for extra focus, and build your daily vocabulary streak."
    )
    body_html = (
        f'<p style="margin:0 0 14px 0;font-size:15px;line-height:1.6;color:#121826;">'
        f"Welcome aboard, <strong>{safe_name}</strong>!"
        f"</p>"
        f'<div style="background-color:#DFF7EF;border:1px solid #129472;border-radius:14px;padding:12px 16px;margin:0 0 18px 0;font-size:13px;font-weight:600;color:#0B6E54;">'
        f"&#10003; {safe_email} is verified and ready to sign in."
        f"</div>"
        f'<p style="margin:0 0 14px 0;font-size:14px;line-height:1.6;color:#4B566B;">'
        "Once you sign in, you&apos;ll complete a quick learning setup so LexiSprint weights your "
        "<strong>Daily Mix</strong> and <strong>FSRS study queue</strong> toward the categories you care about most."
        f"</p>"
        f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="border-collapse:separate;border-spacing:0 8px;">'
        f'<tr><td style="background-color:#FBF7F0;border:1px solid #DED5C5;border-radius:12px;padding:10px 14px;font-size:13px;color:#121826;"><strong>&#10024; Weighted Daily Mix:</strong> 3x priority for your selected focus tracks</td></tr>'
        f'<tr><td style="background-color:#FBF7F0;border:1px solid #DED5C5;border-radius:12px;padding:10px 14px;font-size:13px;color:#121826;"><strong>&#128293; Streak &amp; XP Rings:</strong> Track progress mastered and words left to master</td></tr>'
        f"</table>"
    )
    return subject, text_body, _wrap_themed_shell(
        badge_text="Verified",
        heading="Account verified & ready",
        body_html=body_html,
    )
