"""
Who may use the app: the allow-list in DarAI_AllowedUsers
(sql/sqlserver2025/008_allowed_users.sql), filled in by hand.

Checked at sign-in (POST /api/auth/login, before a DarAI_Users row is
created), on every request (app/api/dependencies.get_current_user), and
before an automatic sync starts (app/services/jobs.start_due_syncs). Admins
are not exempt. Emails are compared trimmed and in lower case.
"""

from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import AllowedUser

# The app's access-denied screen looks for this code (403 responses).
NOT_ALLOWED_CODE = "not_allowed"

# Entra ID-token claims that can carry the person's email, in order of
# preference: preferred_username is the sign-in name (normally the email,
# e.g. name@daralriyadh.com); email is only present when configured; upn
# appears in some token versions.
_EMAIL_CLAIMS = ("preferred_username", "email", "upn")


def normalize_email(value: Optional[str]) -> Optional[str]:
    value = (value or "").strip().lower()
    return value or None


def email_from_claims(claims: dict) -> Optional[str]:
    """The person's email from a validated Entra token, or None if it has none."""
    for name in _EMAIL_CLAIMS:
        email = normalize_email(claims.get(name))
        if email and "@" in email:
            return email
    return None


def is_allowed(db: Session, email: Optional[str]) -> bool:
    """True when the email is in DarAI_AllowedUsers with IsActive = 1."""
    email = normalize_email(email)
    if not email:
        return False
    row = (
        db.query(AllowedUser.Id)
        .filter(func.lower(func.trim(AllowedUser.Email)) == email, AllowedUser.IsActive == True)  # noqa: E712 (SQL "= 1")
        .first()
    )
    return row is not None


def not_allowed(email: Optional[str]) -> HTTPException:
    """The 403 the app turns into its "access not allowed" screen."""
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={
            "code": NOT_ALLOWED_CODE,
            "email": email,
            "message": "Your account doesn't have access to Document AI Assist.",
        },
    )
