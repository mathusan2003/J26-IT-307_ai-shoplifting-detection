"""Server side of the three dashboard modes: access control, shop-owner API, camera health, system info.

Access levels (checked on the server for every request, not only hidden in the UI):
  basic      no login: live feed, people counts, camera status, simple reports
  admin      password: technical tracking data, model selection, analytics, camera settings
  developer  password: everything in admin plus system information and project settings
"""
from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from .camera_health import OBSTRUCTION_TYPES, _LIMITS, HealthConfig, load_config, save_config
from .dashboard_auth import AuthError, AuthStore, allows

COOKIE = "shop_session"

# (match, required role). 'exact' paths must equal the request path, 'prefix' paths start with it.
EXACT_RULES = {
    "/api/state": "admin", "/api/behaviour": "admin", "/api/objects": "admin",
    "/stream_behaviour.mjpg": "admin", "/stream_objects.mjpg": "admin",
    "/api/models": "admin", "/api/architectures": "admin", "/api/model": "admin", "/api/threshold": "admin",
    "/api/comparisons": "admin", "/api/system": "admin",
}
PREFIX_RULES = [
    ("/api/system-info", "developer"),
    ("/api/analytics", "admin"),
    ("/api/access", "admin"),
    ("/api/cameras/health/settings", "admin"),
    ("/api/cameras/health/snapshot", "admin"),
]
# /api/control actions a shop owner may use without logging in
BASIC_CONTROL_ACTIONS = {"open", "select", "pause", "resume"}


def required_role(path: str) -> str:
    if path in EXACT_RULES:
        return EXACT_RULES[path]
    for prefix, role in PREFIX_RULES:
        if path.startswith(prefix):
            return role
    return "basic"


def is_loopback(host: str | None) -> bool:
    try:
        return bool(host) and ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return host in ("localhost", "testclient")


def public_state(payload: dict[str, Any]) -> dict[str, Any]:
    """What a basic-mode client may see of the live state: no model, path or tracking details."""
    return {k: payload.get(k) for k in ("camera", "source", "status", "paused", "source_error", "timestamp")}


class LoginIn(BaseModel):
    role: str | None = None
    username: str | None = None
    password: str
    current_password: str | None = None


class SettingsIn(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)


def install(app, live, data_dir: Path, auth_enabled: bool = True, seed_demo_accounts: bool = False) -> AuthStore:
    data_dir = Path(data_dir)
    auth = AuthStore(data_dir / "auth.json")
    app.state.auth = auth
    if seed_demo_accounts:
        made = auth.seed_demo_accounts()
        if made:  # never log the credentials
            print(f"[auth] local demo accounts created for: {', '.join(made)}. Change their passwords before any network use.")
    health_settings = data_dir / "camera_health_settings.json"

    # ------------------------------------------------------------------ access middleware
    @app.middleware("http")
    async def access_control(request: Request, call_next):
        if not auth_enabled:
            request.state.role = "developer"
            return await call_next(request)
        role = auth.role_for(request.cookies.get(COOKIE))
        request.state.role = role
        need = required_role(request.url.path)
        if not allows(role, need):
            if role == "basic":
                return JSONResponse({"error": f"Login required ({need} access).", "required": need}, status_code=401)
            return JSONResponse({"error": f"{need} access required.", "required": need}, status_code=403)
        return await call_next(request)

    def role_of(request: Request) -> str:
        return getattr(request.state, "role", "basic")

    # ------------------------------------------------------------------ auth
    @app.get("/api/auth/status")
    def auth_status(request: Request):
        role = role_of(request)
        return {"role": role, "username": auth.username(role) if role != "basic" else None,
                "must_change_password": auth.must_change(role) if role != "basic" else False,
                "auth_enabled": auth_enabled,
                "configured": {"admin": auth.configured("admin"), "developer": auth.configured("developer")},
                "local_setup_allowed": is_loopback(request.client.host if request.client else None)}

    @app.post("/api/auth/login")
    def auth_login(payload: LoginIn, request: Request):
        client = request.client.host if request.client else "unknown"
        try:
            token = auth.login(payload.role, payload.password, client, username=payload.username,
                               local_client=is_loopback(client))
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=401)
        role = auth.role_for(token)
        response = JSONResponse({"role": role, "username": auth.username(role), "must_change_password": auth.must_change(role)})
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=8 * 3600)
        return response

    @app.post("/api/auth/logout")
    def auth_logout(request: Request):
        auth.revoke(request.cookies.get(COOKIE))
        response = JSONResponse({"role": "basic"})
        response.delete_cookie(COOKIE)
        return response

    @app.post("/api/auth/setup")
    def auth_setup(payload: LoginIn, request: Request):
        """Set a role's password. First-time setup is allowed only from this computer; changing an
        existing password needs that role (the developer role may change either)."""
        role = payload.role
        if role not in ("admin", "developer"):
            return JSONResponse({"error": "Unknown access level."}, status_code=400)
        current = role_of(request)
        if auth.configured(role):
            if not allows(current, role):
                return JSONResponse({"error": f"Log in as {role} to change this password."}, status_code=403)
            if current == role and not auth.verify(role, payload.current_password or ""):
                return JSONResponse({"error": "The current password is wrong."}, status_code=403)
        elif not is_loopback(request.client.host if request.client else None) and not allows(current, "developer"):
            return JSONResponse({"error": "The first password can only be set from the computer running the dashboard."}, status_code=403)
        try:
            auth.set_password(role, payload.password)
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        response = JSONResponse({"role": role, "configured": True})
        if not allows(current, role):
            response.set_cookie(COOKIE, auth._sign(role), httponly=True, samesite="strict", max_age=8 * 3600)
        return response

    # ------------------------------------------------------------------ camera helpers
    def current_source() -> str | None:
        fn = getattr(live, "_source_name", None)
        return fn() if fn else None

    def camera_rows() -> list[dict[str, Any]]:
        current = current_source()
        status = live.camera_health_status() if hasattr(live, "camera_health_status") else {"status": "idle", "message": "", "active_events": []}
        rows = []
        for item in live.list_sources():
            is_current = item.get("id") == current
            if is_current:
                state, message = status.get("status", "idle"), status.get("message", "")
                if not status.get("monitoring", True) and state == "online":
                    state, message = "paused", "Paused. Press play to resume watching."
            else:
                state, message = "standby", "Not being watched right now"
            rows.append({"id": item.get("id"), "name": item.get("camera") or item.get("label"), "label": item.get("label"),
                         "live_camera": item.get("id") == "webcam", "status": state, "message": message,
                         "watching": is_current, "active_events": len(status.get("active_events", [])) if is_current else 0})
        return rows

    def friendly_events(limit: int = 8, **kw) -> list[dict[str, Any]]:
        from .shop_reports import public_event

        return [public_event(e) for e in live.health_store.query(limit=limit, **kw)]

    # ------------------------------------------------------------------ shop owner (basic)
    @app.get("/api/shop/summary")
    def shop_summary():
        occ = live.occupancy.snapshot()
        today = live.visitors.today()
        status = live.camera_health_status()
        cameras = camera_rows()
        watching = [c for c in cameras if c["watching"]]
        problems = [c for c in watching if c["status"] in ("warning", "offline")]
        if not watching:
            overall = "NO CAMERA SELECTED"
        elif problems:
            overall = "CAMERA NEEDS ATTENTION"
        elif watching[0]["status"] == "paused":
            overall = "CAMERA PAUSED"
        else:
            overall = "ALL WATCHED CAMERAS ONLINE"
        active_events = status.get("active_events", [])
        return {
            "people_inside_now": occ["inside_now"],
            "entered_today": today["entered"], "left_today": today["left"],
            "busiest_today": {"people": today["peak_inside"], "time": today["peak_time"]},
            "hourly_entered_today": today["hourly_entered"],
            "camera_overall": overall,
            "camera": {k: status.get(k) for k in ("camera_label", "status", "message", "monitoring")},
            "cameras": cameras,
            "obstruction_alerts": [{"camera": e["camera_label"], "message": e["message"], "severity": e["severity"],
                                    "since": e["started_at"], "kind": "obstruction" if e["type"] in OBSTRUCTION_TYPES else "status"}
                                   for e in active_events],
            "recent_events": friendly_events(8),
            "playing_demo_clip": (current_source() or "") != "webcam" and current_source() is not None,
            "totals_note": "Today's totals add up everyone the system has counted today, including repeats of recorded clips.",
        }

    PERIODS = {"day": 1, "week": 7, "month": 30}

    def period_arg(period: str) -> str:
        if period not in PERIODS:
            raise ValueError("period must be day, week or month")
        return period

    @app.get("/api/shop/reports")
    def shop_reports(period: str = "week"):
        from .shop_reports import camera_history, visitor_report

        try:
            period = period_arg(period)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        days = PERIODS[period]
        return {"visitors": visitor_report(live.visitors, period),
                "camera_status_history": camera_history(live.health_store, days),
                "obstruction_history": camera_history(live.health_store, days, obstruction_only=True)}

    @app.get("/api/shop/reports/export.csv")
    def shop_reports_csv(period: str = "week", table: str = "visitors"):
        from .shop_reports import camera_history, events_csv, visitor_report, visitors_csv

        try:
            period = period_arg(period)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if table == "visitors":
            text = visitors_csv(visitor_report(live.visitors, period))
        elif table in ("camera_status", "obstructions"):
            text = events_csv(camera_history(live.health_store, PERIODS[period], obstruction_only=(table == "obstructions")))
        else:
            return JSONResponse({"error": "table must be visitors, camera_status or obstructions"}, status_code=400)
        return Response(text, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="shop_{table}_{period}.csv"'})

    @app.get("/api/shop/reports/export.pdf")
    def shop_reports_pdf(period: str = "week"):
        from .shop_reports import camera_history, report_pdf, visitor_report

        try:
            period = period_arg(period)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        days = PERIODS[period]
        data = report_pdf(visitor_report(live.visitors, period), camera_history(live.health_store, days),
                          camera_history(live.health_store, days, obstruction_only=True))
        return Response(data, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="shop_report_{period}.pdf"'})

    @app.get("/api/cameras")
    def cameras():
        return {"cameras": camera_rows()}

    @app.get("/api/cameras/health/events")
    def health_events(request: Request, limit: int = 100, camera: str | None = None, obstruction: bool = False):
        limit = max(1, min(int(limit), 500))
        rows = live.health_store.query(camera_id=camera, limit=limit, obstruction_only=obstruction)
        if allows(role_of(request), "admin"):
            return {"events": rows, "detail": "full"}
        from .shop_reports import public_event

        return {"events": [public_event(r) for r in rows], "detail": "public"}

    # ------------------------------------------------------------------ camera settings (admin)
    @app.get("/api/cameras/health/settings")
    def health_settings_get():
        from dataclasses import asdict

        cfg = load_config(health_settings)
        return {"settings": asdict(cfg), "limits": {k: list(v) for k, v in _LIMITS.items()},
                "defaults": asdict(HealthConfig())}

    @app.post("/api/cameras/health/settings")
    def health_settings_set(payload: SettingsIn):
        from dataclasses import asdict

        try:
            cfg = save_config(health_settings, payload.values)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if hasattr(live, "apply_health_settings"):
            live.apply_health_settings()
        return {"settings": asdict(cfg)}

    SNAPSHOT_NAME = re.compile(r"^[A-Za-z0-9_.\-()]+\.jpg$")

    @app.get("/api/cameras/health/snapshot/{name}")
    def health_snapshot(name: str):
        if not SNAPSHOT_NAME.match(name):
            return JSONResponse({"error": "invalid snapshot name"}, status_code=400)
        path = data_dir / "camera_health" / "snapshots" / name
        if not path.is_file():
            return JSONResponse({"error": "snapshot not found"}, status_code=404)
        return FileResponse(path, media_type="image/jpeg")

    # ------------------------------------------------------------------ developer system information
    from . import system_info

    @app.get("/api/system-info/overview")
    def info_overview():
        return system_info.developer_info(data_dir / "settings.json")

    @app.post("/api/system-info/project")
    def info_project(payload: SettingsIn):
        try:
            data = system_info.save_settings(payload.values, data_dir / "settings.json")
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return {"settings": data}

    @app.get("/api/system-info/model")
    def info_model():
        return system_info.model_info(live.snapshot())

    @app.get("/api/system-info/pipeline")
    def info_pipeline():
        return {"stages": system_info.pipeline_stages(), "tracking": system_info.tracking_info()}

    @app.get("/api/system-info/evaluation")
    def info_evaluation():
        return system_info.evaluation_info(live.snapshot())

    @app.get("/api/system-info/performance")
    def info_performance():
        from .system_monitor import system_stats

        return system_info.performance_info(live.snapshot(), system_stats())

    return auth
