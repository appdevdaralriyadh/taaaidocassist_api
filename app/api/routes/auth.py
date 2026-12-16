"""
POST /api/auth/login -- exchanges a validated Entra token for the app's
own JWT (spec §3.1). Creates the local DarAI_Users row on first login for
an account; every later login for that same account just re-issues a JWT.
Only active people in DarAI_AllowedUsers may sign in (app/services/
access.py); anyone else gets 403 "not_allowed" and no account row.

GET /api/auth/me -- the signed-in user's name and role ('user' / 'admin'),
read fresh from DarAI_Users, so the app can show or hide the admin pages.
"""

import logging

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.auth.entra import validate_entra_token
from app.auth.jwt_handler import create_app_jwt
from app.db.models import ROLE_ADMIN, ROLE_USER, User
from app.db.session import get_db
from app.schemas import LoginRequest, LoginResponse, MeResponse
from app.services import access

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    claims = validate_entra_token(payload.entra_token)

    entra_object_id = claims["oid"]
    display_name = claims.get("name")
    email = access.email_from_claims(claims)

    # Only people in DarAI_AllowedUsers (active) may sign in -- checked
    # before anything is stored, so a refused person gets no account row.
    if not access.is_allowed(db, email):
        logger.warning("Sign-in refused for %s (%s): not an active allowed user", email or "(no email)", display_name)
        raise access.not_allowed(email)

    user = db.query(User).filter(User.EntraObjectId == entra_object_id).first()
    if user is None:
        # First successful Entra login for this account -- create the
        # local record as a normal user. Admins are set by hand in the
        # database (sql/sqlserver2025/007_user_roles.sql).
        user = User(EntraObjectId=entra_object_id, DisplayName=display_name, Role=ROLE_USER, Email=email)
        db.add(user)
        db.commit()
        db.refresh(user)
    elif (display_name and user.DisplayName != display_name) or user.Email != email:
        if display_name:
            user.DisplayName = display_name
        user.Email = email
        db.commit()

    token = create_app_jwt(user_id=user.Id, entra_object_id=user.EntraObjectId)
    return LoginResponse(access_token=token, display_name=user.DisplayName, role=_role(user))


@router.get("/me", response_model=MeResponse)
def me(user: User = Depends(get_current_user)):
    return MeResponse(display_name=user.DisplayName, role=_role(user), is_admin=user.is_admin)


def _role(user: User) -> str:
    return ROLE_ADMIN if user.is_admin else ROLE_USER
