"""Serve the Component 2 React dashboard and live tracking API."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from fastapi import Request  # module level: needed to resolve endpoint annotations
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dashboard" / "ui_build"


class ControlIn(BaseModel):
    action: str
    source: Optional[str] = None
    person_id: Optional[int] = Field(default=None)
    quality: Optional[str] = Field(default=None, description="original, 720p or 480p (preview for viewing only)")


class ModelIn(BaseModel):
    weights: str
    architecture: Optional[str] = Field(default=None, description="e.g. YOLOv8n; must match the checkpoint")


class ThresholdIn(BaseModel):
    value: float


def create_app(session=None, data_dir=None, auth_enabled=True, seed_demo_accounts=False):
    """auth_enabled=False disables the access-control middleware (tests and embedding only)."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    from src.behaviour_bridge import empty_behaviour_state
    from src.live_session import get_session
    from src.object_bridge import empty_object_state

    app = FastAPI(title="Member 2 Tracking Dashboard")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    live = session if session is not None else get_session()
    from src.dashboard_api import BASIC_CONTROL_ACTIONS, allows, install, public_state
    from src.live_session import DATA_DIR

    if hasattr(live, "health_store"):  # the real live session (test fakes have no camera health)
        install(app, live, Path(data_dir) if data_dir else DATA_DIR, auth_enabled=auth_enabled,
                seed_demo_accounts=seed_demo_accounts)

    @app.get("/api/sources")
    def sources(request: Request):
        payload = {"weights": str(live.weights), "videos": live.list_sources()}
        if not allows(getattr(request.state, "role", "developer"), "admin"):
            payload.pop("weights")  # model file paths are for administrators only
        return payload

    @app.get("/api/state")
    def state():
        return live.snapshot()

    @app.get("/api/behaviour")
    def behaviour():
        payload = live.snapshot()
        return payload.get("behaviour") or empty_behaviour_state()

    @app.get("/api/objects")
    def objects():
        payload = live.snapshot()
        return payload.get("objects") or empty_object_state()

    @app.post("/api/control")
    def control(payload: ControlIn, request: Request):
        from fastapi.responses import JSONResponse

        role = getattr(request.state, "role", "developer")
        if not allows(role, "admin") and payload.action not in BASIC_CONTROL_ACTIONS:
            return JSONResponse({"error": "Log in as admin to do that."}, status_code=401)
        try:
            result = live.control(payload.action, payload.source, payload.person_id, payload.quality)
            return result if allows(role, "admin") else public_state(result)
        except ValueError as exc:  # for example a requested preview that does not exist
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/api/models")
    def models():
        from src.model_registry import list_models

        return {"active": live.snapshot().get("model"), "models": list_models()}

    @app.get("/api/architectures")
    def architectures():
        # Read-only. Lists YOLO family/size choices and whether their weights exist locally.
        # Never downloads anything.
        from src.architecture_catalog import architecture_payload

        return {"architectures": architecture_payload(ROOT)}

    @app.post("/api/model")
    def model(payload: ModelIn):
        from fastapi.responses import JSONResponse

        from src.model_registry import ModelRejected

        try:
            return live.set_model(payload.weights, payload.architecture)
        except ModelRejected as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/api/analytics")
    def analytics(series_limit: int = 600):
        # Phase 5: analytics recorded by the live loop for this run. Read-only.
        # Polled by the dashboard, so only the latest series points are returned here.
        data = live.analytics_snapshot()
        limit = max(1, min(int(series_limit), 5000))
        data["series_total"] = len(data["confidence_series"])
        data["confidence_series"] = data["confidence_series"][-limit:]
        if isinstance(data.get("occupancy"), dict) and "series" in data["occupancy"]:
            data["occupancy"]["series"] = data["occupancy"]["series"][-limit:]
        return data

    @app.post("/api/threshold")
    def threshold(payload: ThresholdIn):
        from fastapi.responses import JSONResponse

        try:
            return live.set_confidence_threshold(payload.value)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/api/analytics/export.csv")
    def export_csv(table: str = "tracks"):
        from fastapi.responses import JSONResponse, Response

        from src.analytics_history import confidence_csv, events_csv, tracks_csv

        data = live.analytics_snapshot()
        builders = {
            "tracks": lambda: tracks_csv(data["tracks"]),
            "confidence": lambda: confidence_csv(data["confidence_series"]),
            "events": lambda: events_csv(data["events"]),
        }
        if table not in builders:
            return JSONResponse({"error": "table must be tracks, confidence or events"}, status_code=400)
        return Response(
            builders[table](),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="analytics_{table}.csv"'},
        )

    @app.get("/api/analytics/export.pdf")
    def export_pdf():
        from fastapi.responses import Response

        from src.analytics_history import analytics_pdf

        pdf_bytes = analytics_pdf(live.analytics_snapshot())
        return Response(
            pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="analytics_report.pdf"'},
        )

    @app.get("/api/system")
    def system():
        from src.system_monitor import system_stats

        return system_stats()

    @app.get("/api/comparisons")
    def comparisons():
        # Read-only: returns saved offline comparison results. Never runs a model.
        from src.model_comparison import load_comparisons

        return load_comparisons()

    @app.get("/stream.mjpg")
    def stream():
        boundary = b"--frame"

        def generate():
            import time

            while True:
                jpeg = live.mjpeg_bytes()
                if jpeg:
                    yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.04)

        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/stream_behaviour.mjpg")
    def stream_behaviour():
        boundary = b"--frame"

        def generate():
            import time

            while True:
                jpeg = live.mjpeg_behaviour_bytes()
                if jpeg:
                    yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.04)

        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/stream_objects.mjpg")
    def stream_objects():
        boundary = b"--frame"

        def generate():
            import time

            while True:
                jpeg = live.mjpeg_objects_bytes()
                if jpeg:
                    yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.04)

        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    if DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/{full_path:path}")
        def spa(full_path: str):
            candidate = DIST / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            index = DIST / "index.html"
            if index.is_file():
                return FileResponse(index, headers={"Cache-Control": "no-store"})
            return Response("Dashboard build missing. Run npm run build in dashboard/", status_code=404)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Component 2 tracking dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-demo-accounts", action="store_true", help="do not create local demo Admin/Developer accounts")
    args = parser.parse_args()
    import uvicorn
    from src.dashboard_api import is_loopback

    local_only = is_loopback(args.host) or args.host == "localhost"
    app = create_app(seed_demo_accounts=local_only and not args.no_demo_accounts)
    pending = app.state.auth.must_change_roles() if hasattr(app.state, "auth") else []
    if not local_only and pending:
        raise SystemExit(f"Refusing to listen on {args.host}: the {', '.join(pending)} account(s) still have their initial demo password. Start on 127.0.0.1, sign in, change the passwords (Settings > Access), then restart.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
