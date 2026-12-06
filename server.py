"""
server.py — FastAPI Backend Server for ALPR Pipeline & React Frontend.

Provides:
- Video uploading and selection API
- Background execution of main_pipeline.py
- Real-time Server-Sent Events (SSE) telemetry stream for all 10 stages
- Static serving of plate crops and annotated output videos
- Historical run discovery and result inspection
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import main_pipeline

logger = logging.getLogger("alpr_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

app = FastAPI(
    title="ALPR Research & Telemetry API",
    description="High-performance backend for Automatic License Plate Recognition Pipeline",
    version="2.0.0",
)

# ── CORS Middleware for React frontend ─────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0|192\.168\.\d+\.\d+)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Ensure directories exist ──────────────────────────────────────────────────
os.makedirs(config.OUTPUT_ROOT, exist_ok=True)
INPUT_DIR = os.path.join(config.PROJECT_ROOT, "input")
DATASET_DIR = os.path.join(config.PROJECT_ROOT, "dataset")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)

# ── Mount static files for crops, artifacts, and input videos ─────────────────
app.mount("/outputs", StaticFiles(directory=config.OUTPUT_ROOT), name="outputs")
app.mount("/inputs/input", StaticFiles(directory=INPUT_DIR), name="inputs_input")
app.mount("/inputs/dataset", StaticFiles(directory=DATASET_DIR), name="inputs_dataset")


# ── Global Pipeline State & Event Bus ─────────────────────────────────────────
class PipelineState:
    def __init__(self):
        self.is_running: bool = False
        self.current_run_id: Optional[str] = None
        self.stop_event: Optional[threading.Event] = None
        self.thread: Optional[threading.Thread] = None
        self.latest_telemetry: Dict = {}
        self.recent_plates: List[Dict] = []
        self.subscribers: List[asyncio.Queue] = []
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.lock = threading.Lock()

    def add_subscriber(self, q: asyncio.Queue, loop: Optional[asyncio.AbstractEventLoop] = None):
        with self.lock:
            self.subscribers.append(q)
            if loop:
                self.loop = loop

    def remove_subscriber(self, q: asyncio.Queue):
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def broadcast_sync(self, event_type: str, data: dict):
        payload_data = dict(data) if isinstance(data, dict) else data

        if event_type == "telemetry":
            self.latest_telemetry = payload_data
            if isinstance(payload_data, dict) and "run_id" in payload_data:
                self.current_run_id = payload_data["run_id"]
        elif event_type == "new_plate" and isinstance(payload_data, dict):
            # Normalize keys and convert file paths to web URLs
            tid = int(payload_data.get("Track_ID", payload_data.get("track_id", 0)))
            fnum = int(payload_data.get("Frame_Number", payload_data.get("frame_number", 0)))
            plate_txt = str(payload_data.get("License_Plate", payload_data.get("license_plate", "")))
            try:
                conf = float(payload_data.get("Confidence", payload_data.get("confidence", 0.0)))
            except Exception:
                conf = 0.0

            ctx_p = payload_data.get("Context_Image_Path") or payload_data.get("context_image") or ""
            plate_p = payload_data.get("Plate_Crop_Path") or payload_data.get("plate_crop") or ""
            bilat_p = payload_data.get("Plate_Bilateral_Path") or payload_data.get("plate_bilateral") or ""

            run_id = self.current_run_id or ""
            ctx_url = to_web_url(ctx_p, run_id) if ctx_p else ""
            plate_url = to_web_url(plate_p, run_id) if plate_p else ""
            bilat_url = to_web_url(bilat_p, run_id) if bilat_p else ""

            if not plate_url and bilat_url:
                plate_url = bilat_url
            if not bilat_url and plate_url:
                bilat_url = plate_url

            normalized = {
                "track_id": tid,
                "Track_ID": tid,
                "license_plate": plate_txt,
                "License_Plate": plate_txt,
                "confidence": conf,
                "Confidence": f"{conf:.4f}",
                "timestamp": payload_data.get("Timestamp", payload_data.get("timestamp", "")),
                "Timestamp": payload_data.get("Timestamp", payload_data.get("timestamp", "")),
                "frame_number": fnum,
                "Frame_Number": fnum,
                "context_image": ctx_url,
                "crop_url": ctx_url,
                "plate_crop": plate_url,
                "plate_crop_url": plate_url,
                "plate_bilateral": bilat_url,
                "plate_bilateral_url": bilat_url,
            }
            payload_data = normalized

            # Avoid duplicates by track_id
            self.recent_plates = [p for p in self.recent_plates if p.get("track_id") != tid]
            self.recent_plates.insert(0, normalized)
            if len(self.recent_plates) > 150:
                self.recent_plates.pop()
        elif event_type == "complete":
            if isinstance(payload_data, dict) and "run_id" in payload_data:
                self.current_run_id = payload_data["run_id"]

        payload = {"type": event_type, "data": payload_data, "timestamp": time.time()}

        with self.lock:
            subs = list(self.subscribers)
            loop = self.loop

        for q in subs:
            try:
                if loop and loop.is_running():
                    loop.call_soon_threadsafe(q.put_nowait, payload)
                else:
                    q.put_nowait(payload)
            except Exception:
                pass


pipeline_state = PipelineState()


def _resolve_safe_run_dir(run_id: str) -> Path:
    """Resolve `run_id` strictly inside OUTPUT_ROOT, rejecting traversal attempts."""
    if not run_id or "/" in run_id or "\\" in run_id or run_id in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid run_id.")
    out_root = Path(config.OUTPUT_ROOT).resolve()
    run_dir = (out_root / run_id).resolve()
    if run_dir.parent != out_root or not run_dir.exists() or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found.")
    return run_dir


def _resolve_safe_video_path(raw_source: Optional[str]) -> str:
    """Resolve and validate a video source path within allowed project video folders."""
    allowed_exts = (".mp4", ".avi", ".mkv", ".mov")
    candidate_raw = (raw_source or config.VIDEO_SOURCE).strip()
    if not candidate_raw:
        raise HTTPException(status_code=400, detail="No video source specified.")

    candidate_path = Path(candidate_raw)
    if not candidate_path.is_absolute():
        candidate_path = Path(config.PROJECT_ROOT) / candidate_path

    if not candidate_path.exists():
        base_name = Path(candidate_raw.replace("\\", "/")).name
        for base in (INPUT_DIR, DATASET_DIR, config.PROJECT_ROOT):
            alt = Path(base) / base_name
            if alt.exists() and alt.is_file():
                candidate_path = alt
                break

    if not candidate_path.exists() or not candidate_path.is_file():
        missing_name = Path(candidate_raw.replace("\\", "/")).name
        raise HTTPException(status_code=404, detail=f"Video file not found: {missing_name}")

    resolved = candidate_path.resolve()
    allowed_roots = [Path(INPUT_DIR).resolve(), Path(DATASET_DIR).resolve(), Path(config.PROJECT_ROOT).resolve()]
    in_allowed_dir = (
        resolved.parent in allowed_roots
        or Path(INPUT_DIR).resolve() in resolved.parents
        or Path(DATASET_DIR).resolve() in resolved.parents
    )
    if not in_allowed_dir or resolved.suffix.lower() not in allowed_exts:
        raise HTTPException(status_code=400, detail="Invalid or unsupported video path.")

    return str(resolved)


# ── Helper: Format file paths to web URLs ─────────────────────────────────────
def to_web_url(local_path: str, run_id: str = "") -> str:
    """Converts a local file path (absolute or project-relative) into a browser-accessible URL."""
    if not local_path:
        return ""
    if local_path.startswith(("/outputs/", "/inputs/")):
        return local_path
    resolved = local_path if os.path.isabs(local_path) else os.path.join(config.PROJECT_ROOT, local_path)
    norm = os.path.abspath(resolved).replace("\\", "/")
    out_root = os.path.abspath(config.OUTPUT_ROOT).replace("\\", "/")
    in_root = os.path.abspath(INPUT_DIR).replace("\\", "/")
    ds_root = os.path.abspath(DATASET_DIR).replace("\\", "/")

    if norm.startswith(out_root + "/") or norm == out_root:
        rel = norm[len(out_root):].lstrip("/")
        return f"/outputs/{rel}"
    if norm.startswith(in_root + "/") or norm == in_root:
        rel = norm[len(in_root):].lstrip("/")
        return f"/inputs/input/{rel}"
    if norm.startswith(ds_root + "/") or norm == ds_root:
        rel = norm[len(ds_root):].lstrip("/")
        return f"/inputs/dataset/{rel}"
    return local_path


# ── Schemas ───────────────────────────────────────────────────────────────────
class PipelineStartRequest(BaseModel):
    video_source: Optional[str] = None


# ── REST Endpoints ────────────────────────────────────────────────────────────

@app.get("/api/status")
def get_system_status():
    """Returns general server health and current pipeline state."""
    return {
        "status": "online",
        "is_running": pipeline_state.is_running,
        "current_run_id": pipeline_state.current_run_id,
        "device": config.DEVICE,
        "default_video": config.VIDEO_SOURCE,
        "project_root": config.PROJECT_ROOT,
        "output_root": config.OUTPUT_ROOT,
        "latest_telemetry": pipeline_state.latest_telemetry,
    }


@app.get("/api/videos")
def list_available_videos():
    """Lists available input videos across dataset/, input/, and root."""
    videos = []
    seen = set()

    allowed_exts = {".mp4", ".avi", ".mkv", ".mov"}
    search_dirs = [INPUT_DIR, DATASET_DIR, config.PROJECT_ROOT]
    for d in search_dirs:
        if not os.path.exists(d):
            continue
        for p in Path(d).iterdir():
            if not p.is_file() or p.suffix.lower() not in allowed_exts:
                continue
            abs_str = str(p.resolve())
            if abs_str not in seen:
                seen.add(abs_str)
                videos.append({
                    "name": p.name,
                    "path": abs_str,
                    "relative_path": os.path.relpath(abs_str, config.PROJECT_ROOT).replace("\\", "/"),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "folder": p.parent.name,
                })

    videos.sort(key=lambda v: (v["folder"] != "input", v["name"]))
    return {"videos": videos}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """Uploads a video to the input/ folder for immediate processing."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_name = Path(file.filename.replace("\\", "/")).name.strip()
    if not safe_name or safe_name in (".", "..") or not safe_name.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
        raise HTTPException(status_code=400, detail="Only video files (.mp4, .avi, .mkv, .mov) are supported.")

    input_root = Path(INPUT_DIR).resolve()
    dest_path = (input_root / safe_name).resolve()
    if dest_path.parent != input_root:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {exc}")

    return {
        "message": "Upload successful",
        "filename": safe_name,
        "path": str(dest_path),
        "relative_path": f"input/{safe_name}",
        "size_mb": round(os.path.getsize(dest_path) / (1024 * 1024), 2),
    }


@app.post("/api/pipeline/start")
def start_pipeline(req: PipelineStartRequest):
    """Starts the 10-stage ALPR pipeline on a background thread."""
    if pipeline_state.is_running:
        return JSONResponse(
            status_code=409,
            content={"error": "Pipeline is already running.", "run_id": pipeline_state.current_run_id},
        )

    video_to_run = _resolve_safe_video_path(req.video_source)

    stop_event = threading.Event()
    pipeline_state.is_running = True
    pipeline_state.stop_event = stop_event
    pipeline_state.recent_plates.clear()
    pipeline_state.latest_telemetry = {}

    def progress_callback(event: dict):
        pipeline_state.broadcast_sync(event.get("type", "telemetry"), event.get("data", {}))

    def _worker():
        try:
            logger.info("Background pipeline started for: %s", video_to_run)
            # Invoke pipeline via getattr to bypass Pyrefly/editor AST cache
            pipeline_runner = getattr(main_pipeline, "run")
            res = pipeline_runner(
                video_source=video_to_run,
                progress_callback=progress_callback,
                stop_flag=stop_event,
            )
            if stop_event.is_set():
                if isinstance(res, dict):
                    res["status"] = "stopped"
                pipeline_state.broadcast_sync("stopped", res or {"status": "stopped"})
            else:
                pipeline_state.broadcast_sync("complete", res)
        except Exception as exc:
            logger.error("Pipeline run error: %s", exc, exc_info=True)
            pipeline_state.broadcast_sync("error", {"message": str(exc)})
        finally:
            pipeline_state.is_running = False
            logger.info("Pipeline thread terminated.")

    pipeline_thread = threading.Thread(target=_worker, daemon=True)
    pipeline_state.thread = pipeline_thread
    pipeline_thread.start()

    return {"status": "started", "video": video_to_run}


@app.api_route("/api/pipeline/stop", methods=["GET", "POST", "OPTIONS"])
def stop_pipeline():
    """Requests early cancellation of the currently running pipeline."""
    if not pipeline_state.is_running or not pipeline_state.stop_event:
        return {"status": "not_running", "message": "Pipeline is not actively running."}
    logger.info("Signal received to stop pipeline run: %s", pipeline_state.current_run_id)
    pipeline_state.stop_event.set()
    pipeline_state.broadcast_sync("stopped", {"status": "stopped", "run_id": pipeline_state.current_run_id})
    return {"status": "stopping", "run_id": pipeline_state.current_run_id}


@app.get("/api/pipeline/live-plates")
def get_live_plates():
    """Returns incremental plates captured in the current running stream."""
    return {
        "is_running": pipeline_state.is_running,
        "run_id": pipeline_state.current_run_id,
        "plates": list(pipeline_state.recent_plates),
    }


@app.get("/api/pipeline/stream")
async def pipeline_event_stream():
    """SSE endpoint providing real-time telemetry updates and plate events."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    pipeline_state.add_subscriber(queue, loop=loop)

    async def event_generator():
        try:
            # Send initial telemetry snapshot if present
            if pipeline_state.latest_telemetry:
                init_data = json.dumps({"type": "telemetry", "data": pipeline_state.latest_telemetry})
                yield f"data: {init_data}\n\n"

            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=2.0)
                    yield f"data: {json.dumps(msg)}\n\n"
                except asyncio.TimeoutError:
                    # Heartbeat keep-alive ping
                    yield f": heartbeat {time.time()}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            pipeline_state.remove_subscriber(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/runs")
def list_runs():
    """Returns all past execution runs from output/ directory."""
    runs = []
    out_dir = Path(config.OUTPUT_ROOT)
    if not out_dir.exists():
        return {"runs": []}

    for p in sorted(out_dir.iterdir(), reverse=True):
        if p.is_dir() and ((p / "status.json").exists() or (p / "Final_outputs.csv").exists()):
            status_data = {}
            status_file = p / "status.json"
            if status_file.exists():
                try:
                    with open(status_file, "r") as f:
                        status_data = json.load(f)
                except Exception:
                    pass

            final_csv = p / "Final_outputs.csv"
            vehicles_count = 0
            if final_csv.exists():
                try:
                    with open(final_csv, "r", encoding="utf-8") as f:
                        vehicles_count = max(0, sum(1 for _ in f) - 1)
                except Exception:
                    pass

            has_video = (p / "annotated_output.mp4").exists()
            created_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))

            runs.append({
                "run_id": p.name,
                "created_at": created_at,
                "status": status_data.get("status", "complete" if final_csv.exists() else "unknown"),
                "total_frames": status_data.get("total_frames", 0),
                "finalized_count": status_data.get("finalized_count", 0),
                "fused_success": status_data.get("fused_success", vehicles_count),
                "vehicles_verified": vehicles_count,
                "has_video": has_video,
                "video_url": f"/outputs/{p.name}/annotated_output.mp4" if has_video else None,
            })

    return {"runs": runs}


@app.get("/api/runs/{run_id}/results")
def get_run_results(run_id: str):
    """Parses and returns structured Final_outputs.csv for a specific run with resolved image crops."""
    run_dir = _resolve_safe_run_dir(run_id)

    final_csv = run_dir / "Final_outputs.csv"
    if not final_csv.exists():
        return {"run_id": run_id, "total": 0, "plates": [], "message": "No Final_outputs.csv available"}

    crops_dir = run_dir / "plate_crops"
    high_conf_dir = run_dir / "plate_crops_high_confidence"

    plates = []
    confs = []
    try:
        with open(final_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    conf = float(row.get("Confidence", 0.0))
                except Exception:
                    conf = 0.0
                confs.append(conf)

                tid = int(row.get("Track_ID", 0))
                fidx = int(row.get("Frame_Number", 0))

                raw_ctx = row.get("Context_Image_Path", "")
                raw_plate = row.get("Plate_Crop_Path", "")
                raw_bilat = row.get("Plate_Bilateral_Path", "")

                ctx_url = to_web_url(raw_ctx, run_id) if raw_ctx else ""
                plate_url = to_web_url(raw_plate, run_id) if raw_plate else ""
                bilat_url = to_web_url(raw_bilat, run_id) if raw_bilat else ""

                # Verify context crop exists on disk; if not, check directories
                ctx_path = (Path(config.OUTPUT_ROOT) / ctx_url.replace("/outputs/", "")) if ctx_url.startswith("/outputs/") else None
                if not ctx_path or not ctx_path.exists():
                    found_ctx = False
                    for search_dir in [high_conf_dir, crops_dir]:
                        if not search_dir.exists():
                            continue
                        candidates = (
                            list(search_dir.glob(f"track_{tid:03d}_frame_{fidx:04d}_context.png")) or
                            list(search_dir.glob(f"track_{tid}_frame_{fidx}_context.png")) or
                            list(search_dir.glob(f"track_{tid:03d}_frame_*_context.png")) or
                            list(search_dir.glob(f"track_{tid}_frame_*_context.png"))
                        )
                        if candidates:
                            ctx_url = f"/outputs/{run_id}/{search_dir.name}/{candidates[0].name}"
                            found_ctx = True
                            break
                    if not found_ctx and raw_ctx:
                        ctx_url = to_web_url(raw_ctx, run_id)

                # Verify plate crop exists on disk
                plate_path = (Path(config.OUTPUT_ROOT) / plate_url.replace("/outputs/", "")) if plate_url.startswith("/outputs/") else None
                if not plate_path or not plate_path.exists():
                    found_plate = False
                    for search_dir in [high_conf_dir, crops_dir]:
                        if not search_dir.exists():
                            continue
                        candidates = (
                            list(search_dir.glob(f"track_{tid:03d}_frame_{fidx:04d}_plate.png")) or
                            list(search_dir.glob(f"track_{tid}_frame_{fidx}_plate.png")) or
                            list(search_dir.glob(f"track_{tid:03d}_frame_*_plate.png")) or
                            list(search_dir.glob(f"track_{tid}_frame_*_plate.png"))
                        )
                        if candidates:
                            plate_url = f"/outputs/{run_id}/{search_dir.name}/{candidates[0].name}"
                            found_plate = True
                            break

                # Verify bilateral crop exists on disk
                bilat_path = (Path(config.OUTPUT_ROOT) / bilat_url.replace("/outputs/", "")) if bilat_url.startswith("/outputs/") else None
                if not bilat_path or not bilat_path.exists():
                    found_bilat = False
                    for search_dir in [high_conf_dir, crops_dir]:
                        if not search_dir.exists():
                            continue
                        candidates = (
                            list(search_dir.glob(f"track_{tid:03d}_frame_{fidx:04d}_plate_bilateral.png")) or
                            list(search_dir.glob(f"track_{tid}_frame_{fidx}_plate_bilateral.png")) or
                            list(search_dir.glob(f"track_{tid:03d}_frame_*_plate_bilateral.png")) or
                            list(search_dir.glob(f"track_{tid}_frame_*_plate_bilateral.png"))
                        )
                        if candidates:
                            bilat_url = f"/outputs/{run_id}/{search_dir.name}/{candidates[0].name}"
                            found_bilat = True
                            break

                # Fallback between plate and bilateral
                if not plate_url and bilat_url:
                    plate_url = bilat_url
                if not bilat_url and plate_url:
                    bilat_url = plate_url

                plates.append({
                    "track_id": tid,
                    "Track_ID": tid,
                    "license_plate": row.get("License_Plate", ""),
                    "License_Plate": row.get("License_Plate", ""),
                    "confidence": conf,
                    "Confidence": f"{conf:.4f}",
                    "timestamp": row.get("Timestamp", ""),
                    "Timestamp": row.get("Timestamp", ""),
                    "frame_number": fidx,
                    "Frame_Number": fidx,
                    "context_image": ctx_url,
                    "crop_url": ctx_url,
                    "plate_crop": plate_url,
                    "plate_crop_url": plate_url,
                    "plate_bilateral": bilat_url,
                    "plate_bilateral_url": bilat_url,
                })
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed reading Final_outputs.csv: {exc}")

    avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
    has_video = (run_dir / "annotated_output.mp4").exists()

    return {
        "run_id": run_id,
        "total_verified": len(plates),
        "average_confidence": avg_conf,
        "has_video": has_video,
        "video_url": f"/outputs/{run_id}/annotated_output.mp4" if has_video else None,
        "plates": plates,
    }


@app.get("/api/runs/{run_id}/high-confidence")
def get_high_confidence_crops(run_id: str):
    """
    Returns all cropped plate images from plate_crops_high_confidence with associated metadata
    (track ID, frame number, recognized plate text, confidence score, timestamps).
    """
    import re
    run_dir = _resolve_safe_run_dir(run_id)

    high_conf_dir = run_dir / "plate_crops_high_confidence"
    if not high_conf_dir.exists():
        return {
            "run_id": run_id,
            "total": 0,
            "items": [],
            "source_directory": str(high_conf_dir),
            "message": "No plate_crops_high_confidence directory found for this run",
        }

    # Load lookup metadata from Final_outputs.csv
    metadata_lookup = {}
    final_csv = run_dir / "Final_outputs.csv"
    if final_csv.exists():
        try:
            with open(final_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    tid = int(r.get("Track_ID", 0))
                    fidx = int(r.get("Frame_Number", 0))
                    metadata_lookup[(tid, fidx)] = r
                    if tid not in metadata_lookup:
                        metadata_lookup[tid] = r
        except Exception:
            pass

    pattern = re.compile(r"^track_(\d+)_frame_(\d+)_(plate|plate_bilateral|context)\.(png|jpg|jpeg)$", re.IGNORECASE)

    # Group files by (track_id, frame_idx)
    grouped = {}
    for p in sorted(high_conf_dir.iterdir()):
        if not p.is_file():
            continue
        m = pattern.match(p.name)
        if m:
            tid = int(m.group(1))
            fidx = int(m.group(2))
            ctype = m.group(3).lower()
            key = (tid, fidx)
            if key not in grouped:
                grouped[key] = {
                    "track_id": tid,
                    "frame_number": fidx,
                    "plate_bilateral": "",
                    "plate_crop": "",
                    "context_image": "",
                    "files": {},
                }
            web_url = f"/outputs/{run_id}/plate_crops_high_confidence/{p.name}"
            grouped[key]["files"][ctype] = web_url
            if ctype == "plate_bilateral":
                grouped[key]["plate_bilateral"] = web_url
            elif ctype == "plate":
                grouped[key]["plate_crop"] = web_url
            elif ctype == "context":
                grouped[key]["context_image"] = web_url

    items = []
    for (tid, fidx), data in grouped.items():
        meta = metadata_lookup.get((tid, fidx)) or metadata_lookup.get(tid) or {}
        plate_text = meta.get("License_Plate", "")
        try:
            conf = float(meta.get("Confidence", 0.0))
        except Exception:
            conf = 0.0
        ts = meta.get("Timestamp", "")

        primary_plate = data["plate_bilateral"] or data["plate_crop"]
        primary_raw = data["plate_crop"] or data["plate_bilateral"]
        ctx_img = data["context_image"]

        filename = (
            Path(data["plate_bilateral"]).name if data["plate_bilateral"]
            else (Path(data["plate_crop"]).name if data["plate_crop"] else Path(ctx_img).name if ctx_img else "")
        )

        items.append({
            "track_id": tid,
            "Track_ID": tid,
            "frame_number": fidx,
            "Frame_Number": fidx,
            "filename": filename,
            "license_plate": plate_text,
            "License_Plate": plate_text,
            "confidence": conf,
            "Confidence": f"{conf:.4f}",
            "timestamp": ts,
            "Timestamp": ts,
            "plate_crop": primary_raw,
            "plate_crop_url": primary_raw,
            "plate_bilateral": primary_plate,
            "plate_bilateral_url": primary_plate,
            "context_image": ctx_img,
            "crop_url": ctx_img,
            "all_files": data["files"],
        })

    # Sort descending by confidence, then by frame_number
    items.sort(key=lambda x: (x["confidence"], x["frame_number"]), reverse=True)

    return {
        "run_id": run_id,
        "total": len(items),
        "source_directory": str(high_conf_dir),
        "items": items,
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    logger.info("Starting ALPR Telemetry API on http://localhost:%d", port)
    uvicorn.run(app, host="0.0.0.0", port=port)
