"""FastAPI transport for the local engine."""

import asyncio
import hmac
from contextlib import asynccontextmanager, suppress
from io import BytesIO
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import ValidationError

from .config import EngineConfig, Label
from .engine import BusyError, Engine
from .vision import MODEL_CATALOG


def is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ip_address(host or "").is_loopback
    except ValueError:
        return False


def decode_image(data):
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > 24_000_000:
                raise ValueError("Image exceeds 24 megapixels")
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Invalid JPEG, PNG, or WebP image") from error


def create_app(config: EngineConfig | None = None, *, config_path=None, token=None,
               allow_remote=False, engine: Engine | None = None):
    if allow_remote and (not token or len(token) < 24):
        raise ValueError("Remote binding requires a token of at least 24 characters")
    engine = engine or Engine(config or EngineConfig(), config_path)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        await run_in_threadpool(engine.close)

    app = FastAPI(title="Visual Situation Engine", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine

    def allowed(connection):
        try:
            host = connection.url.hostname
        except ValueError:
            return False
        if not allow_remote and not is_loopback(host):
            return False
        origin = connection.headers.get("origin")
        if origin:
            try:
                parsed = urlsplit(origin)
                return (parsed.scheme in {"http", "https"}
                        and parsed.netloc.lower() == connection.headers.get("host", "").lower())
            except ValueError:
                return False
        return True

    def valid(candidate):
        return isinstance(candidate, str) and hmac.compare_digest(candidate.encode(), token.encode())

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if not allowed(request):
            return JSONResponse({"detail": "Host or origin is not allowed"}, status_code=403)
        public = request.url.path in {"/", "/health"} or request.url.path.startswith("/dashboard/")
        if token and not public:
            scheme, _, candidate = request.headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not valid(candidate):
                return JSONResponse({"detail": "Bearer token required"}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(BusyError)
    async def handle_busy(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/health")
    def health():
        return {"ok": True, "auth_required": bool(token)}

    @app.get("/status")
    def status():
        return engine.status()

    @app.get("/models")
    def models():
        return [{"id": name, **metadata, "patch_size": 14, "reference_image_size": 448,
                 "license": "Apache-2.0", "default": name == "google/tipsv2-b14"}
                for name, metadata in MODEL_CATALOG.items()]

    @app.get("/context")
    def context():
        return engine.get_context()[1]

    @app.get("/events")
    def events(after: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=2000)):
        return engine.get_events(after, limit)

    @app.get("/metrics")
    def metrics():
        return engine.metrics()

    @app.get("/config")
    def settings():
        return engine.config

    @app.put("/config")
    def configure(replacement: EngineConfig):
        engine.replace_config(replacement)
        return engine.config

    @app.post("/labels")
    def update_label(label: Label):
        try:
            return engine.upsert_label(label)
        except ValidationError as error:
            raise HTTPException(422, "Label update exceeds configuration limits") from error

    @app.post("/analyze")
    async def analyze(request: Request, spatial: bool = False):
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type not in {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}:
            raise HTTPException(415, "Upload raw JPEG, PNG, or WebP bytes")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > 12 * 1024 * 1024:
                raise HTTPException(413, "Image exceeds 12 MiB")
            data.extend(chunk)
        try:
            image = await run_in_threadpool(decode_image, data)
            return await run_in_threadpool(lambda: engine.analyze(image, spatial=spatial))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except (OSError, RuntimeError, ImportError) as error:
            if isinstance(error, BusyError):
                raise
            raise HTTPException(503, f"Inference failed: {error}") from error

    @app.post("/capture/start", status_code=202)
    def start():
        engine.start()
        return engine.status()

    @app.post("/capture/stop")
    def stop():
        return engine.stop()

    @app.get("/preview.jpg", response_class=Response)
    def preview():
        with engine.state_lock:
            jpeg = None if engine.stop_signal.is_set() else engine.preview
        if jpeg is None:
            raise HTTPException(404, "No preview frame")
        return Response(jpeg, media_type="image/jpeg")

    async def stream(socket: WebSocket, channel: str):
        if not allowed(socket):
            await socket.close(code=1008)
            return
        await socket.accept()
        receiver = None
        try:
            if token:
                payload = await asyncio.wait_for(socket.receive_json(), timeout=5)
                if not isinstance(payload, dict) or not valid(payload.get("token")):
                    await socket.close(code=1008)
                    return
            receiver = asyncio.create_task(socket.receive())
            revision = -1
            if channel == "events":
                try:
                    cursor = int(socket.query_params.get("after", "0"))
                    if cursor < 0:
                        raise ValueError
                except ValueError:
                    await socket.close(code=1008)
                    return
            while True:
                if channel == "events":
                    for event in engine.get_events(cursor, 100):
                        await socket.send_json(event)
                        cursor = event["id"]
                elif channel == "context":
                    current, snapshot = engine.get_context()
                    if current != revision:
                        await socket.send_json(snapshot)
                        revision = current
                else:
                    await socket.send_json(await run_in_threadpool(engine.metrics))
                completed, _ = await asyncio.wait({receiver}, timeout=1 if channel == "metrics" else .12)
                if completed:
                    if receiver.result()["type"] == "websocket.disconnect":
                        return
                    receiver = asyncio.create_task(socket.receive())
        except (WebSocketDisconnect, OSError):
            return
        except (ValueError, TimeoutError, KeyError, TypeError):
            with suppress(RuntimeError, WebSocketDisconnect):
                await socket.close(code=1008)
        finally:
            if receiver is not None:
                receiver.cancel()
                with suppress(asyncio.CancelledError, WebSocketDisconnect):
                    await receiver

    @app.websocket("/ws/events")
    async def event_socket(socket: WebSocket):
        await stream(socket, "events")

    @app.websocket("/ws/context")
    async def context_socket(socket: WebSocket):
        await stream(socket, "context")

    @app.websocket("/ws/metrics")
    async def metric_socket(socket: WebSocket):
        await stream(socket, "metrics")

    dashboard = Path(__file__).with_name("dashboard")

    @app.get("/", include_in_schema=False)
    def home():
        return Response((dashboard / "index.html").read_bytes(), media_type="text/html")

    app.mount("/dashboard", StaticFiles(directory=dashboard), name="dashboard")
    return app
