"""
Shared FastAPI dependencies.
"""

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.auth.jwt_handler import decode_app_jwt
from app.db.models import User
from app.db.session import get_db
from app.services import access

_bearer_scheme = HTTPBearer(auto_error=True)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Security(_bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """
    Resolves the app JWT from the Authorization header into a DarAI_Users
    row -- *who* is calling. The row (and so the role) is read on every
    request, so a role changed in the database counts straight away.
    Admin-only routes use require_admin below.

    The allow-list (DarAI_AllowedUsers, app/services/access.py) is checked
    here too, so IsActive = 0 blocks a signed-in person straight away (403
    "not_allowed"). A row without an Email yet (signed in before the list
    existed) gets 401, which makes the app sign in again -- that sign-in
    stores the email and checks the list.
    """
    claims = decode_app_jwt(credentials.credentials)
    user = db.get(User, int(claims["sub"]))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer exists.",
        )
    if not user.Email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Please sign in again.",
        )
    if not access.is_allowed(db, user.Email):
        raise access.not_allowed(user.Email)
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    """
    For admin-only routes (Settings, Data Management): 403 for anyone whose
    DarAI_Users.Role isn't 'admin'.
    """
    if not user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only an administrator can do this.",
        )
    return user
