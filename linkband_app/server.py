"""Local web server: REST for controls, one WebSocket that pushes ~5 updates/s.

Run:  python -m linkband_app            (then open http://127.0.0.1:8000)
"""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import dsp
from .engine import Engine, LiveSource, ReplaySource

ROOT = Path(__file__).resolve().parent.parent  # repo root
SESSIONS_DIRS = [ROOT / "sessions", ROOT / "recordings"]
STATIC = Path(__file__).resolve().parent / "static"

engine = Engine(ROOT / "recordings")

SAMPLING_NOTE = (
    "The Link Band streams EEG at 250 Hz, PPG at 50 Hz and ACC at ~25 Hz (measured). "
    "The BLE protocol the capture tool uses (taken from the vendor SDK) has no command to change "
    "the device's sampling rate: the only writable characteristic is an undocumented 'start' write. "
    "So this setting changes the analysis window, not the device rate. If the professor's SDK has a "
    "rate command, it can be added in linkband_capture/transport.py."
)


async def ticker():
    i = 0
    while True:
        await asyncio.sleep(0.2)
        i += 1
        # features run once a second even with no browser open, so a
        # recording or baseline never misses rows
        features = None
        if i % 5 == 0 and engine.source:
            try:
                features = engine.features()
            except Exception as exc:  # never let one bad window stop the ticker
                engine.status(f"analysis error: {exc}")
        if not engine.clients:
            continue
        try:
            msg = {"type": "tick", "state": engine.state(), "signals": engine.signals()}
        except Exception as exc:
            msg = {"type": "tick", "state": engine.state(), "signals": {}}
            engine.status(f"display error: {exc}")
        if i % 5 == 0:
            msg["rates"] = engine.rates()
            msg["features"] = features
        text = json.dumps(msg)
        for ws in list(engine.clients):
            try:
                await ws.send_text(text)
            except Exception:
                engine.clients.discard(ws)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(ticker())
    yield
    task.cancel()
    await engine.stop()


app = FastAPI(title="Link Band dashboard", lifespan=lifespan)


@app.get("/")
def index():
    # no-cache so a browser never keeps showing an old version of the page
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    engine.clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        engine.clients.discard(websocket)


@app.get("/api/info")
def info():
    return {"indices": dsp.INDICES, "bands": dsp.BANDS, "sampling_note": SAMPLING_NOTE}


@app.get("/api/sessions")
def sessions():
    out = []
    for base in SESSIONS_DIRS:
        if not base.exists():
            continue
        for d in sorted(base.iterdir()):
            if (d / "eeg.csv").exists():
                out.append({"path": d.relative_to(ROOT).as_posix(), "name": d.name, "recorded_here": base.name == "recordings"})
    return out


@app.get("/api/recordings")
def recordings():
    out = []
    base = ROOT / "recordings"
    for f in sorted(base.glob("*/summary.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    return out


class SourceReq(BaseModel):
    mode: str  # live | mock | replay
    device: str | None = None
    session: str | None = None
    speed: float = 1.0


@app.post("/api/source")
async def set_source(req: SourceReq):
    if req.mode == "live":
        if not req.device:
            raise HTTPException(400, "device name (LXB-...) or address is required")
        src = LiveSource(engine, device=req.device)
    elif req.mode == "mock":
        src = LiveSource(engine, mock=True)
    elif req.mode == "replay":
        path = (ROOT / (req.session or "")).resolve()
        if ROOT not in path.parents or not (path / "eeg.csv").exists():
            raise HTTPException(400, "unknown session folder")
        src = ReplaySource(engine, path, speed=req.speed)
    else:
        raise HTTPException(400, "mode must be live, mock or replay")
    await engine.start(src)
    return engine.state()


@app.post("/api/stop")
async def stop():
    await engine.stop()
    return engine.state()


class RecordReq(BaseModel):
    name: str
    subject: str = ""


@app.post("/api/record/start")
def record_start(req: RecordReq):
    try:
        name = engine.start_recording(req.name, req.subject)
    except FileExistsError:
        raise HTTPException(400, "a recording with that name already exists")
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    return {"recording": name}


@app.post("/api/record/stop")
def record_stop():
    return {"stopped": engine.stop_recording()}


class MarkerReq(BaseModel):
    text: str


@app.post("/api/marker")
def marker(req: MarkerReq):
    engine.marker(req.text.strip()[:80])
    return engine.state()


class BaselineReq(BaseModel):
    seconds: float = 60


@app.post("/api/baseline")
def baseline(req: BaselineReq):
    try:
        engine.start_baseline(max(10.0, min(req.seconds, 300.0)))
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    return engine.state()


@app.post("/api/baseline/clear")
def baseline_clear():
    engine.baseline = None
    engine.baseline_collect = None
    return engine.state()


class SettingsReq(BaseModel):
    window_s: float


@app.post("/api/settings")
def settings(req: SettingsReq):
    if req.window_s not in (2, 4, 8):
        raise HTTPException(400, "window_s must be 2, 4 or 8")
    engine.window_s = float(req.window_s)
    return engine.state()
