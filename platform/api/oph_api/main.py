"""
OPH platform API (FastAPI). Everything under /api requires the login cookie except /api/health and /api/auth/*.

  uvicorn oph_api.main:app --host 0.0.0.0 --port 8000
"""
import os
import sys
import contextlib

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from oph_common import config, db
from . import auth

sys.path.insert(0, config.OPH_ROOT)

@contextlib.asynccontextmanager
async def lifespan(app):
    os.makedirs(config.DATA_ROOT, exist_ok=True)
    db.init()
    yield


app = FastAPI(title="OPH platform", version="1.0", docs_url="/api/docs", openapi_url="/api/openapi.json",
              lifespan=lifespan)
OPEN = ("/api/health", "/api/auth/")


@app.middleware("http")
async def require_login(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api") and not path.startswith(OPEN) and not auth.is_authenticated(request.cookies):
        msg = "login required" if auth.PASSWORD or auth.DISABLED else "APP_PASSWORD is not set on the server (.env)"
        return JSONResponse({"detail": msg}, status_code=401)
    return await call_next(request)


@app.get("/api/health")
def health():
    from oph_common.events import r
    ok_redis = True
    try:
        r().ping()
    except Exception:
        ok_redis = False
    return {"ok": True, "redis": ok_redis, "auth": "disabled" if auth.DISABLED else
            ("configured" if auth.PASSWORD else "missing APP_PASSWORD")}


from . import routes_projects, routes_uploads, routes_jobs, routes_system, routes_editor  # noqa: E402

app.include_router(auth.router)
for m in (routes_projects, routes_uploads, routes_jobs, routes_system, routes_editor):
    app.include_router(m.router)
