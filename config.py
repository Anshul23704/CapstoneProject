"""
config.py — Single source of truth for paths, thresholds and constants.

WHY THIS FILE EXISTS
─────────────────────
Every stage previously hardcoded its own copy of model paths
(E:\\Capstone\\...), class-id sets, and thresholds. That's how stage6 and
main_pipeline.py ended up with two different, silently-diverging copies of
license_complies_format/format_license, and how VEHICLE_CLASSES in
main_pipeline.py (which included motorcycles) drifted from the {car,bus,truck}
set used in stage2. Centralizing these here means every stage config
dataclass now *derives its defaults* from one place instead of restating them.

All paths are resolvable from environment variables so the pipeline runs on
any machine/CI box, not just the one with an E:\\ drive.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import os

# Ensure Transformers only uses PyTorch (disables broken/partial TensorFlow checks)
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["USE_TORCH"] = "1"

try:
    import torch
    _env_dev = os.getenv("DEVICE", "").strip().lower()
    if _env_dev in ("cuda", "mps", "cpu"):
        DEVICE = _env_dev
    elif torch.cuda.is_available():
        DEVICE = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"
except Exception:
    DEVICE = os.getenv("DEVICE", "cpu")

PROJECT_ROOT = os.path.abspath(os.getenv("PROJECT_ROOT", os.path.dirname(os.path.abspath(__file__))))


def _find_first_existing(*candidates: str | None, default: str) -> str:
    """Helper to locate the first existing file or directory among candidates, falling back cleanly."""
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    return os.path.abspath(default) if default else ""


# ── Directory Layout ──────────────────────────────────────────────────────────
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(PROJECT_ROOT, "models"))

OUTPUT_ROOT = os.path.abspath(os.getenv("OUTPUT_ROOT", os.path.join(PROJECT_ROOT, "output")))

# ── TrOCR Custom OCR Model Checkpoint ─────────────────────────────────────────
TROCR_MODEL_PATH = os.getenv(
    "TROCR_MODEL_PATH",
    _find_first_existing(
        os.path.join(PROJECT_ROOT, "model_checkpoint"),
        default=os.path.join(PROJECT_ROOT, "model_checkpoint"),
    )
)

SAMPLE_CROPS_DIR = os.getenv(
    "SAMPLE_CROPS_DIR",
    _find_first_existing(
        os.path.join(PROJECT_ROOT, "sample_crops"),
        default=os.path.join(PROJECT_ROOT, "sample_crops"),
    )
)

def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@lru_cache(maxsize=1)
def _yolo_fp16_item() -> tuple[str, int | bool]:
    try:
        from ultralytics.cfg import DEFAULT_CFG

        if hasattr(DEFAULT_CFG, "quantize") or (isinstance(DEFAULT_CFG, dict) and "quantize" in DEFAULT_CFG):
            return ("quantize", 16)
    except Exception:
        pass
    return ("half", True)


def yolo_fp16_kwargs() -> dict[str, int | bool]:
    """Return Ultralytics FP16 kwarg (`quantize=16` on modern Ultralytics, else legacy `half=True`)."""
    key, val = _yolo_fp16_item()
    return {key: val}


def _select_yolo_model(stem: str, fallback_candidates: tuple[str, ...], default: str) -> str:
    """
    Pick the fastest runnable YOLO artifact for the current OS & accelerator:
      - macOS MPS  : PyTorch (.pt) (CoreML .mlpackage disabled to preserve accuracy)
      - NVIDIA CUDA: TensorRT FP16 (.engine) -> PyTorch (.pt, FP16) -> ONNX (.onnx)
      - CPU        : OpenVINO (*_openvino_model) -> ONNX (.onnx) -> PyTorch (.pt)
    """
    candidates: list[str] = []
    if DEVICE == "mps":
        candidates.extend(fallback_candidates)
    elif DEVICE == "cuda":
        if _has_module("tensorrt"):
            candidates.append(os.path.join(MODEL_DIR, f"{stem}.engine"))
        candidates.extend(fallback_candidates)
        if _has_module("onnxruntime"):
            candidates.append(os.path.join(MODEL_DIR, f"{stem}.onnx"))
    else:
        if _has_module("openvino"):
            candidates.append(os.path.join(MODEL_DIR, f"{stem}_openvino_model"))
        if _has_module("onnxruntime"):
            candidates.append(os.path.join(MODEL_DIR, f"{stem}.onnx"))
        candidates.extend(fallback_candidates)
    return _find_first_existing(*candidates, default=default)


# ── Vehicle and Plate YOLO Detectors ──────────────────────────────────────────
VEHICLE_MODEL_PATH = os.getenv(
    "VEHICLE_MODEL_PATH",
    _select_yolo_model(
        "yolo11m",
        (
            os.path.join(MODEL_DIR, "yolo11m.pt"),
            os.path.join(PROJECT_ROOT, "yolo11m.pt"),
        ),
        default="yolo11m.pt",
    ),
)

_PLATE_STEM = "best_640x1280" if float(os.getenv("PLATE_CROP_TOP_RATIO", str(1.0 / 3.0))) >= 0.30 else "best"
PLATE_MODEL_PATH = os.getenv(
    "PLATE_MODEL_PATH",
    _select_yolo_model(
        _PLATE_STEM,
        (
            os.path.join(MODEL_DIR, "license_plate_yolo26m-3", "weights", "best.pt"),
            os.path.join(MODEL_DIR, "best.pt"),
            os.path.join(PROJECT_ROOT, "models", "best.pt"),
            os.path.join(PROJECT_ROOT, "best.pt"),
        ),
        default=os.path.join(MODEL_DIR, "best.pt"),
    ),
)

# ── Video Source (Input) ──────────────────────────────────────────────────────
# Change this filename to whatever video you want to run:
INPUT_VIDEO_NAME = "test3.mp4"

VIDEO_SOURCE = os.getenv(
    "VIDEO_SOURCE",
    INPUT_VIDEO_NAME if os.path.isabs(INPUT_VIDEO_NAME) else _find_first_existing(
        os.path.join(PROJECT_ROOT, INPUT_VIDEO_NAME),
        os.path.join(PROJECT_ROOT, "dataset", INPUT_VIDEO_NAME),
        os.path.join(PROJECT_ROOT, "input", INPUT_VIDEO_NAME),
        default=os.path.join(PROJECT_ROOT, INPUT_VIDEO_NAME),
    )
)

# ── Vehicle classes (COCO ids) ────────────────────────────────────────────────
# COCO class IDs: 2: car, 3: motorcycle/bike, 5: bus, 7: truck
VEHICLE_CLASS_IDS = {2, 3, 5, 7}   # Cars, Bikes, Buses, Trucks

# ── Detection / tracking ──────────────────────────────────────────────────────
DETECTION_CONF_THRESHOLD = 0.25
DETECTION_IOU_THRESHOLD  = 0.45
VEHICLE_DETECT_IMGSZ     = 640
YOLO_BATCH_SIZE          = max(1, int(os.getenv("YOLO_BATCH_SIZE", "8")))
YOLO_USE_FP16            = os.getenv("YOLO_USE_FP16", "false").lower() in ("true", "1", "yes")
CONCURRENT_DETECTORS     = os.getenv("CONCURRENT_DETECTORS", "true").lower() in ("true", "1", "yes")
MAX_FRAME_SIZE           = 1920   # resize cap before detection (GPU memory)

TRACK_BUFFER            = 90     # DEAD / UNUSED: BoT-SORT uses ultralytics botsort.yaml defaults; not passed to model.track()
TRACK_MATCH_THRESHOLD   = 0.45   # DEAD / UNUSED: BoT-SORT uses ultralytics botsort.yaml defaults; not passed to model.track()

# ── Buffering (Stage 3) ───────────────────────────────────────────────────────
# Unlimited buffering: a vehicle keeps all its frames until it leaves the scene.
BUFFER_MAX_SIZE          = None   # None = keep all frames (no sliding window pop)
BUFFER_TIMEOUT_FRAMES    = 90     # synchronized with TRACK_BUFFER (90 frames)
BUFFER_FORCE_FINALIZE_AT = None   # None = do not force finalize; let vehicle track complete naturally
ROI_PAD                  = 80     # px padding around vehicle bbox for the stored ROI

# ── Finalization (Stage 4) ────────────────────────────────────────────────────
# Slide 16: "Ensure minimum frame count for reliable processing". Abstract
# (Slide 4) promises tracking "across 5-7 frames". The old default (1) enforced
# nothing. We don't require the full 5-7 (short tracks near frame edges are
# common and still useful), but we do require enough frames for temporal
# fusion to mean something.
MIN_FRAMES_FOR_RELIABLE = 3
AREA_STD_THRESHOLD      = 5000.0
DIVERSITY_RATIO_LIMIT   = 0.95

# ── Job creation (Stage 5) ────────────────────────────────────────────────────
TOP_K_FRAMES    = int(os.getenv("TOP_K_FRAMES", "25"))
BLUR_THRESHOLD  = 80.0   # Laplacian variance below this = too blurry/occluded

# ── Plate detection (Stage 2.5) ────────────────────────────────────────────────
# ARCHITECTURE CHANGE: plate detection used to run inside Stage 6's worker
# threads, on a small padded per-vehicle crop, independently for every one
# of a vehicle's top-k selected frames (up to TOP_K_FRAMES detector calls
# PER VEHICLE, each at a different effective resolution depending on that
# crop's size). Two runs of tuning that in isolation both regressed
# (imgsz guesses that shrank small crops further; IoA slack that let in
# non-plate rectangles) — the crop-based approach fights itself no matter
# how the knobs are set, because the detector never sees a plate at the
# scale/context it's actually good at.
#
# Plate detection now runs ONCE PER FRAME, on the FULL frame, at a fixed
# resolution sized to the ingestion frame itself — the same way your
# reference full-frame OCR tool sees it. One detector call finds every
# plate in that frame for every vehicle at once. Association to a specific
# track happens afterward in Stage 3, in full-frame coordinates only — no
# ROI offsets anywhere, which removes the entire class of coordinate bugs
# the last two tuning passes were fighting.
# Optional static top-crop ratio for dashcam footage (removes sky/overhead region
# while preserving full bottom road-band height and full horizontal resolution).
PLATE_CROP_TOP_RATIO = float(os.getenv("PLATE_CROP_TOP_RATIO", str(1.0 / 3.0)))
PLATE_CONF_THRESHOLD = 0.30
# Ingestion frames run at native resolution (target_resolution=None).
# When top 1/3rd is cropped (4:3 2592x1944 -> 2592x1296), rectangular 640x1280
# preserves full 1280px plate width while cutting vertical compute in half.
_USE_RECT_ROAD_MODEL = PLATE_CROP_TOP_RATIO >= 0.30
PLATE_DETECT_IMGSZ: int | tuple[int, int] = (640, 1280) if _USE_RECT_ROAD_MODEL else 1280
if (
    not PLATE_MODEL_PATH.lower().endswith(".pt")
    and "640x1280" not in os.path.basename(PLATE_MODEL_PATH)
):
    PLATE_DETECT_IMGSZ = 1280
MIN_PLATE_AREA        = 80   # px^2
MIN_PLATE_ASPECT_RATIO = 1.10  # allows 2-line square plates (~1.1-1.3) while rejecting extreme square/vertical artifacts
MAX_PLATE_ASPECT_RATIO = 5.5   # filters out overly wide trim strips

PLATE_PADDING       = 10   # fallback px padding around matched plate box
PLATE_PADDING_RATIO = float(os.getenv("PLATE_PADDING_RATIO", "0.08"))
PLATE_PADDING_MIN   = int(os.getenv("PLATE_PADDING_MIN", "4"))
PLATE_PADDING_MAX   = int(os.getenv("PLATE_PADDING_MAX", "14"))
PLATE_UPSCALE_FACTOR = 2.0  # DEAD / UNUSED: legacy EasyOCR crop upscaling factor; TrOCR takes raw crops directly

# Slide 5 panel-feedback commitment: association is by Intersection-over-Area
# (of the plate box), not strict containment. Threshold kept moderate (not
# loosened further) now that both boxes live in the same full-frame
# coordinate space — the earlier IoA rejections were partly a byproduct of
# ROI-local coordinate drift, not the threshold itself.
PLATE_VEHICLE_IOA_THRESHOLD = 0.35

# The vehicle (COCO) detector's box is frequently a few % too tight around
# the visible body and clips the rear bumper/plate region, especially at an
# angle. Expand the vehicle box by this fraction of its own height *only*
# for the plate-association test (never for cropping/storage/CSV output).
# Applied once, in full-frame coordinates, to every vehicle — unlike the
# previous per-ROI version this can't accidentally pull in a NEIGHBORING
# vehicle's plate, because association now happens against the specific
# frame's specific vehicle box, at the same scale the detector actually ran.
VEHICLE_BBOX_ASSOC_EXPAND = 0.12

# ── Worker pool / OCR (Stage 6) ────────────────────────────────────────────────
# TrOCR model runs batched inference per vehicle track.
# TEMPORARY: 1 worker avoids loading 3x TrOCR checkpoints & GPU/MPS contention.
# Revisit once decoupled CPU prep + single batched GPU worker (or option E) is in place.
NUM_WORKERS = int(os.getenv("NUM_WORKERS", "1"))     # concurrent worker threads for crop preparation and dispatch
TROCR_MAX_BATCH_SIZE = max(1, int(os.getenv("TROCR_MAX_BATCH_SIZE", "32")))
TROCR_MIN_CONF_THRESHOLD = float(os.getenv("TROCR_MIN_CONF_THRESHOLD", "0.35"))  # Minimum confidence to accept a raw TrOCR candidate
TROCR_USE_FP16 = os.getenv("TROCR_USE_FP16", "false").lower() in ("true", "1", "yes")

# ── Temporal fusion (Stage 7) ─────────────────────────────────────────────────
MIN_READINGS_FOR_FUSION = int(os.getenv("MIN_READINGS_FOR_FUSION", "2"))

# ── Final Outputs Filtering ───────────────────────────────────────────────────
FINAL_OUTPUT_CONF_THRESHOLD = float(os.getenv("FINAL_OUTPUT_CONF_THRESHOLD", "0.20"))  # Minimum confidence required for high-confidence final output table
HIGH_CONF_CROP_THRESHOLD = float(os.getenv("HIGH_CONF_CROP_THRESHOLD", "0.40"))     # Threshold for routing plate crops to the high confidence folder
SAVE_CROPS = os.getenv("SAVE_CROPS", "true").lower() in ("true", "1", "yes")
SAVE_ALL_CROPS = os.getenv("SAVE_ALL_CROPS", "false").lower() in ("true", "1", "yes")
PNG_COMPRESSION = int(os.getenv("PNG_COMPRESSION", "1"))


def print_config_summary() -> None:
    """Prints a human-readable diagnostics table of resolved paths and device status."""
    print("=" * 70)
    print("ALPR Pipeline Configuration Summary (CapstoneCustomOCR)")
    print("=" * 70)
    print(f"  PROJECT_ROOT       : {PROJECT_ROOT}")
    print(f"  DEVICE             : {DEVICE}")
    print(f"  MODEL_DIR          : {MODEL_DIR} ({'EXISTS' if os.path.exists(MODEL_DIR) else 'NOT FOUND'})")
    print(f"  VEHICLE_MODEL_PATH : {VEHICLE_MODEL_PATH} ({'EXISTS' if os.path.exists(VEHICLE_MODEL_PATH) else 'AUTO-DOWNLOAD / FILENAME'})")
    print(f"  PLATE_MODEL_PATH   : {PLATE_MODEL_PATH} ({'EXISTS' if os.path.exists(PLATE_MODEL_PATH) else 'NOT FOUND'})")
    print(f"  TROCR_MODEL_PATH   : {TROCR_MODEL_PATH} ({'EXISTS' if os.path.exists(TROCR_MODEL_PATH) else 'NOT FOUND'})")
    print(f"  SAMPLE_CROPS_DIR   : {SAMPLE_CROPS_DIR} ({'EXISTS' if os.path.exists(SAMPLE_CROPS_DIR) else 'NOT FOUND'})")
    print(f"  VIDEO_SOURCE       : {VIDEO_SOURCE} ({'EXISTS' if os.path.exists(VIDEO_SOURCE) else 'NOT FOUND'})")
    print(f"  OUTPUT_ROOT        : {OUTPUT_ROOT}")
    print(f"  NUM_WORKERS        : {NUM_WORKERS}")
    print(f"  TROCR_MIN_CONF     : {TROCR_MIN_CONF_THRESHOLD}")
    print(f"  TROCR_USE_FP16     : {TROCR_USE_FP16}")
    print("=" * 70)


if __name__ == "__main__":
    print_config_summary()

