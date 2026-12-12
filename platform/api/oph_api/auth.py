"""
Single-password login. APP_PASSWORD (from .env) is required; the API refuses to serve anything but /api/health
without it (unless AUTH_DISABLED=1 for a local dev laptop). A successful login sets an HttpOnly signed session cookie
(itsdangerous, SESSION_SECRET; a random secret is generated and kept on the data volume if unset).
nginx protects /tensorboard/ with auth_request -> GET /api/auth/check.
"""
import os
import hmac
import time
import secrets

from fastapi import APIRouter, HTTPException, Request, Response
from itsdangerous import TimestampSigner, BadSignature, SignatureExpired
from pydantic import BaseModel

from oph_common import config

COOKIE = "oph_session"
MAX_AGE = int(os.environ.get("SESSION_HOURS", "168")) * 3600
PASSWORD = os.environ.get("APP_PASSWORD", "")
DISABLED = os.environ.get("AUTH_DISABLED", "0") == "1"
SECURE_COOKIE = os.environ.get("COOKIE_SECURE", "0") == "1"
_fails = {}


def _secret():
    s = os.environ.get("SESSION_SECRET")
    if s:
        return s
    p = os.path.join(config.DATA_ROOT, ".session_secret")
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        s = secrets.token_hex(32)
        os.makedirs(config.DATA_ROOT, exist_ok=True)
        with open(p, "w") as f:
            f.write(s)
        os.chmod(p, 0o600)
        return s


_signer = None


def signer():
    global _signer
    if _signer is None:
        _signer = TimestampSigner(_secret())
    return _signer


def is_authenticated(cookies):
    if DISABLED:
        return True
    if not PASSWORD:
        return False
    tok = cookies.get(COOKIE)
    if not tok:
        return False
    try:
        signer().unsign(tok, max_age=MAX_AGE)
        return True
    except (BadSignature, SignatureExpired):
        return False


router = APIRouter(prefix="/api/auth", tags=["auth"])


class Login(BaseModel):
    password: str


@router.post("/login")
def login(body: Login, request: Request, response: Response):
    if DISABLED:
        return {"ok": True, "auth": "disabled"}
    if not PASSWORD:
        raise HTTPException(503, "APP_PASSWORD is not set on the server (.env)")
    ip = request.headers.get("x-real-ip") or (request.client.host if request.client else "?")
    n, t = _fails.get(ip, (0, 0.0))
    if n >= 5 and time.time() - t < 300:
        raise HTTPException(429, "too many failed logins, wait 5 minutes")
    if not hmac.compare_digest(body.password.encode(), PASSWORD.encode()):
        _fails[ip] = (n + 1, time.time())
        time.sleep(1.0)
        raise HTTPException(401, "wrong password")
    _fails.pop(ip, None)
    response.set_cookie(COOKIE, signer().sign(secrets.token_hex(8)).decode(), max_age=MAX_AGE, httponly=True,
                        samesite="strict", secure=SECURE_COOKIE, path="/")
    return {"ok": True}


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.get("/check")
def check(request: Request):
    if not is_authenticated(request.cookies):
        raise HTTPException(401, "login required")
    return {"ok": True}


@router.get("/me")
def me(request: Request):
    return {"authenticated": is_authenticated(request.cookies), "auth_disabled": DISABLED,
            "password_configured": bool(PASSWORD)}
