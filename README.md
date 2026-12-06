# Automatic License Plate Recognition (ALPR) Pipeline

A multi-stage **Automatic License Plate Recognition (ALPR)** and **Vehicle Tracking** pipeline powered by **YOLOv11 + BoT-SORT**, a fine-tuned **YOLO License Plate Detector**, and a custom fine-tuned **TrOCR** (`VisionEncoderDecoderModel`) OCR engine, with a **FastAPI** backend and **React** dashboard.

---

## Architecture Overview

1. **Stage 1 (`stage1_frame_ingestion.py`):** Native-resolution video decoding via OpenCV.
2. **Stage 2 (`stage2_detection_tracking.py`):** Vehicle detection (`models/yolo11m.pt`) and BoT-SORT tracking (`botsort.yaml`) for cars, motorcycles, buses, and trucks.
3. **Stage 2.5 (`plate_detection.py`):** Full-frame license plate detection (`models/best.pt`) once per frame at `imgsz=1280`.
4. **Stage 3 (`stage3_active_buffering.py`):** Per-track vehicle ROI buffering and IoA plate-to-vehicle association.
5. **Stage 4 (`stage4_vehicle_finalization.py`):** Track validation (`MIN_FRAMES_FOR_RELIABLE = 3`) and quality flags.
6. **Stage 5 (`stage5_job_creation.py`):** Sharpness, plate area, and confidence ranking to select top-$K$ (`15`) frames per vehicle.
7. **Stage 6 (`stage6_worker_pool.py`, `ocr_engine/`):** Multi-threaded batched inference using the custom fine-tuned TrOCR model (`model_checkpoint/`) and 39-token `CharacterTokenizer`.
8. **Stage 7 (`stage7_temporal_fusion.py`, `plate_utils.py`):** Confidence-weighted character-level majority voting and Indian license plate positional/state-code normalization.
9. **Stage 8 (`stage8_database_analytics.py`):** SQLite persistence (`results.db`), plate-guided trajectory stitching, analytics charts, and `Final_outputs.csv` / `Final_outputs.md`.
10. **Stage 9 (`stage9_interpolation.py`):** Linear bounding-box interpolation (`results_rich_interpolated.csv`).
11. **Stage 10 (`stage10_visualize.py`):** Annotated MP4 rendering (**currently disabled** in `main_pipeline.py`).

---

## Directory Layout

```text
CapstoneCustomOCR/
├── config.py                    # Centralized relative paths, thresholds, and device selection
├── main_pipeline.py             # Main pipeline orchestrator
├── server.py                    # FastAPI backend + SSE telemetry stream
├── plate_detection.py           # Stage 2.5: full-frame plate detection
├── plate_utils.py               # Geometry (IoA), sharpness, and plate formatting helpers
├── stage1_frame_ingestion.py    # Stage 1: video frame ingestion
├── stage2_detection_tracking.py # Stage 2: vehicle detection & BoT-SORT tracking
├── stage3_active_buffering.py   # Stage 3: track buffering & plate matching
├── stage4_vehicle_finalization.py # Stage 4: track finalization
├── stage5_job_creation.py       # Stage 5: top-K frame selection
├── stage6_worker_pool.py        # Stage 6: batched TrOCR worker pool
├── stage7_temporal_fusion.py    # Stage 7: multi-frame character voting
├── stage8_database_analytics.py # Stage 8: SQLite storage, stitching & analytics
├── stage9_interpolation.py      # Stage 9: bounding-box interpolation
├── stage10_visualize.py         # Stage 10: MP4 visualization (currently disabled)
├── ocr_engine/                  # TrOCR inference engine & 39-token CharacterTokenizer
├── model_checkpoint/            # Fine-tuned TrOCR weights & offline configs
├── models/                      # YOLO weights (yolo11m.pt, best.pt)
├── sample_crops/                # Sample plate crops for engine smoke-testing
├── test_engine.py               # Standalone TrOCR verification script
├── evaluation/                  # Accuracy evaluator (compare_plates.py + ActualPlates/)
├── frontend/                    # React dashboard UI
├── dataset/                     # Place input videos here (or upload via UI into input/)
├── requirements.txt             # Standard Python dependencies (macOS MPS / Linux / CPU)
├── requirements-cuda.txt        # CUDA 12.4 Python dependencies (Windows / Linux NVIDIA GPU)
├── setup.sh                     # Backup setup script (macOS / Linux)
└── setup.bat                    # Backup setup script (Windows)
```

---

## Setup & Installation (Python 3.12.6 Verified)

> **Prerequisites:** Python **3.12.6** (3.10–3.12 supported) and Node.js/npm (for the React dashboard).  
> Tip: If you have [`uv`](https://docs.astral.sh/uv/) installed, replacing `pip install` with `uv pip install` installs dependencies much faster.

### 1. Create a Virtual Environment & Install Python Dependencies

**macOS (Apple Silicon MPS / Intel) or Linux (default):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell or CMD):**
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip

:: Choose ONE of the following:
pip install -r requirements.txt          &:: CPU-only
pip install -r requirements-cuda.txt     &:: NVIDIA GPU (CUDA 12.4)
```

*(On Linux with an NVIDIA GPU where you want explicit CUDA 12.4 wheels, you can also use `pip install -r requirements-cuda.txt`.)*

**Backup Setup Scripts:** If you prefer an automated helper, [setup.sh](setup.sh) (macOS/Linux) and [setup.bat](setup.bat) (Windows, pass `cuda` for CUDA 12.4) are included strictly as backup convenience wrappers.

### 2. Verify Models & TrOCR Smoke Test

Ensure `models/yolo11m.pt`, `models/best.pt`, and `model_checkpoint/model.safetensors` are present, then run:

```bash
python config.py
python test_engine.py
```

### 3. Install Frontend Dependencies (React UI)

```bash
cd frontend
npm install
cd ..
```

---

## Running the Pipeline (Two-Terminal Setup)

### Terminal 1 — FastAPI Backend (port `8000`)

Activate your `.venv`, then run:
```bash
python server.py
```

### Terminal 2 — React Dashboard (port `3001` per `frontend/.env`)

```bash
cd frontend
npm start
```

Open `http://127.0.0.1:3001`, upload a video (saved to `input/`) or pick one placed in `dataset/`, and click **Start Pipeline**.

> **Note:** Stage 10 (`annotated_output.mp4` video rendering) is currently disabled in `main_pipeline.py`; the React UI shows Stage 10 as disabled.

### Optional: CLI-Only Execution

Place a video in `dataset/` (or pass `VIDEO_SOURCE`):

```bash
# macOS / Linux
VIDEO_SOURCE="dataset/test3.mp4" python main_pipeline.py

# Windows (CMD)
set VIDEO_SOURCE=dataset\test3.mp4 && python main_pipeline.py
```

Outputs are written to `output/<YYYYMMDD_HHMMSS>/`.

---

## Accuracy Evaluation

Compare a run against ground-truth plates in `evaluation/ActualPlates/`:

```bash
python evaluation/compare_plates.py test3
python evaluation/compare_plates.py test3 --run output/<YYYYMMDD_HHMMSS>
```
