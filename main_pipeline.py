

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from queue import Empty, Queue
from typing import Callable, List, Optional

import config
import cv2
import pandas as pd
from stage1_frame_ingestion      import FrameIngestionStage, FrameIngestionConfig
from stage2_detection_tracking   import DetectionTrackingStage, DetectionConfig
from plate_detection             import PlateDetectionStage, PlateDetectionConfig
from stage3_active_buffering     import ActiveBufferingStage, BufferingConfig
from stage4_vehicle_finalization import VehicleFinalizationStage, FinalizationConfig
from stage5_job_creation         import JobCreationStage, JobCreationConfig
from stage6_worker_pool          import WorkerPoolStage, WorkerConfig, RecognitionStatus
from stage7_temporal_fusion      import TemporalFusionStage, FusionConfig
from stage8_database_analytics   import DatabaseAnalyticsStage, DatabaseConfig
from stage9_interpolation        import interpolate_csv
# Stage 10 video annotation is currently disabled (see bottom of run())
# from stage10_visualize         import render_annotated_video


logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger(__name__)


RUN_ID          = ""
OUTPUT_DIR      = ""
RICH_CSV_PATH   = ""
RAW_CSV_PATH    = ""
DB_PATH         = ""
ANNOTATED_VIDEO = ""

_RICH_FIELDS = [
    "frame_nmr", "car_id",
    "car_bbox", "license_plate_bbox",
    "license_plate_bbox_score",
    "license_number", "license_number_score",
]


def _portable_relpath(path: str, base: str) -> str:
    """Return a POSIX-style path relative to `base` when possible, else normalized path."""
    if not path:
        return ""
    try:
        return os.path.relpath(os.path.abspath(path), os.path.abspath(base)).replace("\\", "/")
    except ValueError:
        return os.path.abspath(path).replace("\\", "/")


def _result_consumer(
    result_q: Queue,
    stop_event: threading.Event,
    fusion: TemporalFusionStage,
    db: DatabaseAnalyticsStage,
    run_id: str,
    rows: List[dict],
    raw_rows: List[dict],
    stats: dict,
    crops_dir: str,
    progress_callback: Optional[Callable[[dict], None]] = None,
    timings: Optional[dict] = None,
) -> None:
    """
    Runs on its own thread. Drains RecognitionResults from Stage 6's worker
    pool, applies Stage 7 temporal fusion across each vehicle's
    frame_readings, writes the fused result to Stage 8's DB, and stages CSV
    rows for two separate outputs:

    - `rows` (-> results_rich.csv): only frames from tracks whose FUSED
      result is fully valid — used for Stage 9 interpolation and the
      "confirmed plate" analytics/count.
    - `raw_rows` (-> results_raw_detections.csv): EVERY frame with a
      matched plate detection, regardless of whether that track's fusion
      ever validated — this is what Stage 10 draws boxes from now, so the
      video shows every real detection instead of only fully-validated
      ones. Label uses the per-frame OCR text if present, else the track's
      fused text once known, else blank (box drawn, no label).

    Exits once stop_event is set AND the queue has been fully drained —
    stop_event alone isn't enough because workers may still be flushing
    their last results when shutdown begins.
    """
    # Initialize incremental state
    rich_file = open(RICH_CSV_PATH, "a", newline="", encoding="utf-8")
    raw_file = open(RAW_CSV_PATH, "a", newline="", encoding="utf-8")
    rich_writer = csv.DictWriter(rich_file, fieldnames=_RICH_FIELDS)
    raw_writer = csv.DictWriter(raw_file, fieldnames=_RICH_FIELDS)
    
    best_detections = {}
    valid_count = 0

    try:
        cap = cv2.VideoCapture(active_video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
    except Exception:
        fps = 30.0

    while True:
        try:
            result = result_q.get(timeout=0.5)
        except Empty:
            if stop_event.is_set():
                break
            continue

        try:
            t_cons0 = time.perf_counter()
            fused_text, fused_conf, is_valid = "", 0.0, False

            if result.status == RecognitionStatus.SUCCESS and result.frame_readings:
                readings_for_fusion = [(r[0], r[1], r[5]) if len(r) > 5 else (r[0], r[1]) for r in result.frame_readings]
                fused_text, fused_conf, is_valid = fusion.process(readings_for_fusion)

                db.insert_result(
                    run_id=run_id,
                    track_id=result.track_id,
                    job_id=result.job_id,
                    plate_text=fused_text,
                    confidence=fused_conf,
                    status=result.status.name,
                    is_valid=is_valid,
                    plate_bbox=result.plate_bbox,
                    num_readings=len(result.frame_readings),
                    winner_branch=result.winner_branch,
                    avg_sharpness=result.avg_sharpness,
                )

                if is_valid and fused_text:
                    for r in result.frame_readings:
                        vehicle_bbox, plate_bbox_full, frame_idx = r[2], r[3], r[4]
                        if plate_bbox_full is None:
                            continue
                        row = {
                            "frame_nmr":                frame_idx,
                            "car_id":                   result.track_id,
                            "car_bbox":                 "[{} {} {} {}]".format(*vehicle_bbox),
                            "license_plate_bbox":       "[{} {} {} {}]".format(*plate_bbox_full),
                            "license_plate_bbox_score": f"{fused_conf:.4f}",
                            "license_number":           fused_text,
                            "license_number_score":     f"{fused_conf:.4f}",
                        }
                        rows.append(row)
                        rich_writer.writerow(row)
                    rich_file.flush()
                    stats["fused_success"] += 1
                    valid_count += 1
                    
                    # Track high confidence outputs live
                    if fused_conf >= config.FINAL_OUTPUT_CONF_THRESHOLD:
                        current_best = best_detections.get(result.track_id)
                        if not current_best or fused_conf > float(current_best.get("Confidence", 0)):
                            # get best reading frame
                            best_reading = max(result.frame_readings, key=lambda r: r[1]) if result.frame_readings else None
                            best_frame = best_reading[4] if best_reading else result.frame_readings[0][4]
                            sec = best_frame / fps
                            ts = f"{int(sec//3600):02d}:{int((sec%3600)//60):02d}:{sec%60:06.3f}"
                            
                            high_conf_dir = os.path.join(OUTPUT_DIR, "plate_crops_high_confidence")
                            context_f = ""
                            plate_b_f = ""
                            plate_raw_f = ""

                            for cand_dir in [high_conf_dir, crops_dir]:
                                if not os.path.exists(cand_dir):
                                    continue
                                c_cand = os.path.join(cand_dir, f"track_{int(result.track_id):03d}_frame_{best_frame:04d}_context.png")
                                pb_cand = os.path.join(cand_dir, f"track_{int(result.track_id):03d}_frame_{best_frame:04d}_plate_bilateral.png")
                                pr_cand = os.path.join(cand_dir, f"track_{int(result.track_id):03d}_frame_{best_frame:04d}_plate.png")
                                if not context_f and os.path.exists(c_cand):
                                    context_f = c_cand
                                if not plate_b_f and os.path.exists(pb_cand):
                                    plate_b_f = pb_cand
                                if not plate_raw_f and os.path.exists(pr_cand):
                                    plate_raw_f = pr_cand

                            if not context_f:
                                context_f = os.path.join(crops_dir, f"track_{int(result.track_id):03d}_frame_{best_frame:04d}_context.png")
                            if not plate_raw_f:
                                plate_raw_f = plate_b_f or os.path.join(crops_dir, f"track_{int(result.track_id):03d}_frame_{best_frame:04d}_plate.png")
                            if not plate_b_f:
                                plate_b_f = plate_raw_f

                            rel_ctx = _portable_relpath(context_f, config.PROJECT_ROOT)
                            rel_plate = _portable_relpath(plate_raw_f, config.PROJECT_ROOT)
                            rel_bilat = _portable_relpath(plate_b_f, config.PROJECT_ROOT)
                            
                            best_detections[result.track_id] = {
                                "track_id":                  int(result.track_id),
                                "Track_ID":                  int(result.track_id),
                                "license_plate":             fused_text,
                                "License_Plate":             fused_text,
                                "confidence":                round(fused_conf, 4),
                                "Confidence":                f"{fused_conf:.4f}",
                                "avg_sharpness":             round(result.avg_sharpness, 2),
                                "Avg_Sharpness":             f"{result.avg_sharpness:.2f}",
                                "timestamp":                 ts,
                                "Timestamp":                 ts,
                                "frame_number":              best_frame,
                                "Frame_Number":              best_frame,
                                "context_image":             rel_ctx,
                                "Context_Image_Path":        rel_ctx,
                                "plate_crop":                rel_plate,
                                "Plate_Crop_Path":           rel_plate,
                                "plate_bilateral":           rel_bilat,
                                "Plate_Bilateral_Path":      rel_bilat,
                            }
                            if progress_callback:
                                try:
                                    progress_callback({
                                        "type": "new_plate",
                                        "data": best_detections[result.track_id],
                                    })
                                except Exception:
                                    pass
            else:
                db.insert_result(
                    run_id=run_id,
                    track_id=result.track_id,
                    job_id=result.job_id,
                    plate_text="",
                    confidence=0.0,
                    status=result.status.name,
                    is_valid=False,
                    num_readings=len(result.frame_readings),
                    winner_branch=result.winner_branch,
                    avg_sharpness=result.avg_sharpness,
                )
                stats["no_plate"] += 1

            # Raw stream — every real detection, not just validated ones.
            for (vehicle_bbox, plate_bbox_full, frame_idx, ocr_text, ocr_conf) in result.raw_detections:
                if plate_bbox_full is None:
                    continue
                label = ocr_text or (fused_text if is_valid else "")
                score = ocr_conf if ocr_text else (fused_conf if is_valid else 0.0)
                raw_row = {
                    "frame_nmr":                frame_idx,
                    "car_id":                   result.track_id,
                    "car_bbox":                 "[{} {} {} {}]".format(*vehicle_bbox),
                    "license_plate_bbox":       "[{} {} {} {}]".format(*plate_bbox_full),
                    "license_plate_bbox_score": f"{score:.4f}",
                    "license_number":           label,
                    "license_number_score":     f"{score:.4f}",
                }
                raw_rows.append(raw_row)
                raw_writer.writerow(raw_row)
            raw_file.flush()
            
            # Periodically write Final_outputs and Preprocessing comparison
            t_io0 = time.perf_counter()
            if valid_count > 0 and valid_count % 5 == 0:
                final_outputs_csv = os.path.join(OUTPUT_DIR, "Final_outputs.csv")
                final_outputs_md  = os.path.join(OUTPUT_DIR, "Final_outputs.md")
                
                high_conf_outputs = list(best_detections.values())
                high_conf_outputs.sort(key=lambda x: (x["Frame_Number"], x["Track_ID"]))
                
                if high_conf_outputs:
                    with open(final_outputs_csv, "w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=list(high_conf_outputs[0].keys()))
                        writer.writeheader()
                        writer.writerows(high_conf_outputs)
                    
                    with open(final_outputs_md, "w", encoding="utf-8") as f:
                        f.write(f"# High-Confidence License Plate Outputs — Run {RUN_ID}\\n\\n")
                        f.write(f"**Confidence Threshold:** $\\\\ge {config.FINAL_OUTPUT_CONF_THRESHOLD:.2f}$ | **Total Verified Vehicles:** {len(high_conf_outputs)}\\n\\n")
                        f.write("| Track ID | License Plate | Confidence | Avg Sharpness | Timestamp | Frame | Context Image | Plate Crop |\\n")
                        f.write("| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |\\n")
                        for item in high_conf_outputs:
                            ctx_abs = os.path.join(config.PROJECT_ROOT, item['Context_Image_Path']) if not os.path.isabs(item['Context_Image_Path']) else item['Context_Image_Path']
                            plt_abs = os.path.join(config.PROJECT_ROOT, item['Plate_Bilateral_Path']) if not os.path.isabs(item['Plate_Bilateral_Path']) else item['Plate_Bilateral_Path']
                            ctx_link = f"[View Context ROI]({_portable_relpath(ctx_abs, OUTPUT_DIR)})"
                            plate_link = f"[View Plate]({_portable_relpath(plt_abs, OUTPUT_DIR)})"
                            f.write(f"| **{item['Track_ID']}** | `{item['License_Plate']}` | **{item['Confidence']}** | {item['Avg_Sharpness']} | `{item['Timestamp']}` | {item['Frame_Number']} | {ctx_link} | {plate_link} |\\n")
                
                db.dump_preprocessing_csv(run_id=run_id, output_dir=OUTPUT_DIR)
                valid_count += 1  # prevent triggering multiple times for the same count
            if timings is not None:
                io_s = time.perf_counter() - t_io0
                timings["consumer_periodic_io_s"] = timings.get("consumer_periodic_io_s", 0.0) + io_s
                timings["consumer_fusion_db_s"] = timings.get("consumer_fusion_db_s", 0.0) + ((t_io0 - t_cons0))
                
        except Exception:
            logger.exception("result_consumer failed on job=%s track=%s",
                              result.job_id, result.track_id)
        finally:
            result_q.task_done()
            
    # Cleanup files
    rich_file.close()
    raw_file.close()


def run(
    video_source: Optional[str] = None,
    progress_callback: Optional[Callable[[dict], None]] = None,
    stop_flag: Optional[threading.Event] = None,
    max_frames: Optional[int] = None,
    *args,
    **kwargs,
) -> dict:
    global RUN_ID, OUTPUT_DIR, RICH_CSV_PATH, RAW_CSV_PATH, DB_PATH, ANNOTATED_VIDEO
    t_run0 = time.perf_counter()
    timings = {
        "startup_vehicle_model_s": 0.0,
        "startup_plate_model_s": 0.0,
        "startup_trocr_workers_s": 0.0,
        "startup_other_s": 0.0,
        "ingest_wait_s": 0.0,
        "stage2_vehicle_track_s": 0.0,
        "stage2_5_plate_detect_s": 0.0,
        "stage2_plus_2_5_wall_s": 0.0,
        "plate_detect_calls": 0,
        "plate_detect_skipped": 0,
        "stage3_buffering_s": 0.0,
        "stage4_5_finalize_dispatch_s": 0.0,
        "telemetry_status_io_s": 0.0,
        "flush_dispatch_s": 0.0,
        "worker_drain_s": 0.0,
        "postprocess_stitch_csv_s": 0.0,
        "stage8_report_s": 0.0,
        "final_outputs_export_s": 0.0,
        "stage9_interpolation_s": 0.0,
        "consumer_fusion_db_s": 0.0,
        "consumer_periodic_io_s": 0.0,
    }

    RUN_ID     = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = os.path.join(config.OUTPUT_ROOT, RUN_ID)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    RICH_CSV_PATH   = os.path.join(OUTPUT_DIR, "results_rich.csv")
    RAW_CSV_PATH    = os.path.join(OUTPUT_DIR, "results_raw_detections.csv")
    DB_PATH         = os.path.join(OUTPUT_DIR, "results.db")
    ANNOTATED_VIDEO = os.path.join(OUTPUT_DIR, "annotated_output.mp4")

    active_video = video_source or config.VIDEO_SOURCE
    logger.info("Loading models (vehicle=%s, plate=%s, device=%s)...",
                config.VEHICLE_MODEL_PATH, config.PLATE_MODEL_PATH, config.DEVICE)

    t0 = time.perf_counter()
    detection_tracking = DetectionTrackingStage(DetectionConfig())
    timings["startup_vehicle_model_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    plate_detector      = PlateDetectionStage(PlateDetectionConfig())
    timings["startup_plate_model_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    buffering           = ActiveBufferingStage(BufferingConfig())
    finalization        = VehicleFinalizationStage(FinalizationConfig())

    processing_queue: Queue = Queue()
    result_queue:     Queue = Queue()

    job_creator = JobCreationStage(processing_queue, JobCreationConfig())
    crops_dir   = os.path.join(OUTPUT_DIR, "plate_crops")
    high_conf_crops_dir = os.path.join(OUTPUT_DIR, "plate_crops_high_confidence")
    os.makedirs(crops_dir, exist_ok=True)
    os.makedirs(high_conf_crops_dir, exist_ok=True)
    timings["startup_other_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    worker_pool = WorkerPoolStage(
        processing_queue, result_queue,
        num_workers=config.NUM_WORKERS,
        config=WorkerConfig(
            save_crops=config.SAVE_CROPS,
            save_all_crops=config.SAVE_ALL_CROPS,
            png_compression=config.PNG_COMPRESSION,
            crops_dir=crops_dir,
            high_conf_crops_dir=high_conf_crops_dir,
            high_conf_threshold=config.HIGH_CONF_CROP_THRESHOLD,
            max_batch_size=config.TROCR_MAX_BATCH_SIZE,
        ),
    )
    timings["startup_trocr_workers_s"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    fusion = TemporalFusionStage(FusionConfig())
    db     = DatabaseAnalyticsStage(DatabaseConfig(db_path=DB_PATH))

    rows: List[dict] = []
    raw_rows: List[dict] = []
    stats = {"fused_success": 0, "no_plate": 0}
    stop_event = threading.Event()
    
    # Initialize CSV headers for live streaming
    with open(RICH_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_RICH_FIELDS)
        writer.writeheader()
    with open(RAW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_RICH_FIELDS)
        writer.writeheader()

    worker_pool.start()
    consumer_thread = threading.Thread(
        target=_result_consumer,
        args=(result_queue, stop_event, fusion, db, RUN_ID, rows, raw_rows, stats, crops_dir, progress_callback, timings),
        daemon=True,
    )
    consumer_thread.start()

    ingestion = FrameIngestionStage(
        FrameIngestionConfig(
            source=active_video,
            target_resolution=None,
            prefetch_size=max(8, config.YOLO_BATCH_SIZE * 2),
        )
    )
    timings["startup_other_s"] = round(timings["startup_other_s"] + (time.perf_counter() - t0), 4)

    finalized_count = 0
    logger.info("Starting pipeline on %s (outputs -> %s)", active_video, OUTPUT_DIR)

    def _timed_plate_detect_batch(frames_batch):
        t_p0 = time.perf_counter()
        dets = plate_detector.process_batch(frames_batch)
        return dets, time.perf_counter() - t_p0

    plate_executor = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="plate-det")
        if config.CONCURRENT_DETECTORS
        else None
    )

    try:
        with ingestion:
            total_frames = ingestion.source_frame_count
            frame_iter = iter(ingestion.frames())
            batch_size = max(1, config.YOLO_BATCH_SIZE)
            frames_seen_so_far = 0
            exhausted = False

            while not exhausted:
                if max_frames is not None and frames_seen_so_far >= max_frames:
                    break
                if stop_flag and stop_flag.is_set():
                    logger.info("Pipeline stop requested early.")
                    break

                target_n = batch_size if max_frames is None else min(batch_size, max_frames - frames_seen_so_far)
                batch_items = []
                t_wait0 = time.perf_counter()
                for _ in range(target_n):
                    item = next(frame_iter, None)
                    if item is None:
                        exhausted = True
                        break
                    batch_items.append(item)
                timings["ingest_wait_s"] += time.perf_counter() - t_wait0

                if not batch_items:
                    break

                frames_seen_so_far += len(batch_items)
                batch_frames = [it[0] for it in batch_items]

                if plate_executor is not None:
                    # ── Concurrent batched Stage 2 (vehicle+track) & Stage 2.5 (plate) ──
                    t_pair0 = time.perf_counter()
                    plate_future = plate_executor.submit(_timed_plate_detect_batch, batch_frames)
                    t0 = time.perf_counter()
                    track_maps = detection_tracking.process_batch(batch_frames)
                    timings["stage2_vehicle_track_s"] += time.perf_counter() - t0

                    plate_batches, plate_dt = plate_future.result()
                    timings["stage2_5_plate_detect_s"] += plate_dt
                    timings["stage2_plus_2_5_wall_s"] += time.perf_counter() - t_pair0
                    timings["plate_detect_calls"] += len(batch_frames)
                else:
                    # ── Sequential batched fallback ────────────────────────────────────
                    t_pair0 = time.perf_counter()
                    t0 = time.perf_counter()
                    track_maps = detection_tracking.process_batch(batch_frames)
                    timings["stage2_vehicle_track_s"] += time.perf_counter() - t0

                    non_empty_indices = [idx for idx, tm in enumerate(track_maps) if tm]
                    plate_batches = [() for _ in batch_frames]
                    if non_empty_indices:
                        t0 = time.perf_counter()
                        non_empty_plates = plate_detector.process_batch([batch_frames[idx] for idx in non_empty_indices])
                        timings["stage2_5_plate_detect_s"] += time.perf_counter() - t0
                        for idx, dets in zip(non_empty_indices, non_empty_plates):
                            plate_batches[idx] = dets
                        timings["plate_detect_calls"] += len(non_empty_indices)
                    timings["plate_detect_skipped"] += len(batch_frames) - len(non_empty_indices)
                    timings["stage2_plus_2_5_wall_s"] += time.perf_counter() - t_pair0

                for (frame, frame_idx, ts), track_map, plate_detections in zip(batch_items, track_maps, plate_batches):
                    if stop_flag and stop_flag.is_set():
                        logger.info("Pipeline stop requested early.")
                        exhausted = True
                        break

                    # ── Stage 3: buffer per-vehicle frames, match plates by IoA ─────
                    t0 = time.perf_counter()
                    ready_buffers = buffering.update(
                        track_map, frame, frame_idx, ts, plate_detections=plate_detections
                    )
                    timings["stage3_buffering_s"] += time.perf_counter() - t0

                    # ── Stage 4 + 5: finalize -> dispatch async job ─────────────────
                    t0 = time.perf_counter()
                    for buf in ready_buffers:
                        fv = finalization.process(buf)
                        if fv is None:
                            continue
                        finalized_count += 1
                        job_creator.dispatch(fv)   # non-blocking: workers pick this up
                    timings["stage4_5_finalize_dispatch_s"] += time.perf_counter() - t0

                    t0 = time.perf_counter()
                    sys.stdout.write(
                        f"\rFrame {frame_idx + 1}/{max(total_frames, 1)} | "
                        f"Active:{buffering.active_count} | "
                        f"Finalized:{finalized_count} | "
                        f"OK:{stats['fused_success']} | "
                        f"NoPlate:{stats['no_plate']}"
                    )
                    sys.stdout.flush()

                    # Write status.json for GUI (throttled to avoid synchronous disk I/O every frame)
                    if frame_idx % 10 == 0 or (total_frames > 0 and frame_idx + 1 >= total_frames):
                        try:
                            status_dict = {
                                "frame_idx": frame_idx + 1,
                                "total_frames": total_frames,
                                "active_count": buffering.active_count,
                                "finalized_count": finalized_count,
                                "fused_success": stats["fused_success"],
                                "no_plate": stats["no_plate"],
                                "status": "running"
                            }
                            with open(os.path.join(OUTPUT_DIR, "status.json"), "w") as f:
                                json.dump(status_dict, f)
                        except Exception:
                            pass

                    if progress_callback and (frame_idx % 2 == 0 or frame_idx + 1 == total_frames):
                        try:
                            progress_callback({
                                "type": "telemetry",
                                "data": {
                                    "frame_idx": frame_idx + 1,
                                    "total_frames": total_frames,
                                    "fps": round(ingestion.actual_fps, 1),
                                    "active_count": buffering.active_count,
                                    "finalized_count": finalized_count,
                                    "fused_success": stats["fused_success"],
                                    "no_plate": stats["no_plate"],
                                    "status": "running",
                                    "run_id": RUN_ID,
                                }
                            })
                        except Exception:
                            pass
                    timings["telemetry_status_io_s"] += time.perf_counter() - t0

                if max_frames is not None and frames_seen_so_far >= max_frames:
                    logger.info("Reached max_frames=%d cap.", max_frames)
                    break
    finally:
        if plate_executor is not None:
            plate_executor.shutdown(wait=True)

    print()
    if stop_flag and stop_flag.is_set():
        logger.info("Pipeline stop requested early. Halting immediately and draining remaining queues...")
        while not processing_queue.empty():
            try:
                processing_queue.get_nowait()
                processing_queue.task_done()
            except Exception:
                break
        worker_pool.shutdown()
        stop_event.set()
        consumer_thread.join(timeout=3)
        db.close()
        try:
            with open(os.path.join(OUTPUT_DIR, "status.json"), "w") as f:
                json.dump({
                    "frame_idx": frame_idx + 1 if 'frame_idx' in locals() else 0,
                    "total_frames": total_frames if 'total_frames' in locals() else 0,
                    "active_count": 0,
                    "finalized_count": finalized_count,
                    "fused_success": stats["fused_success"],
                    "no_plate": stats["no_plate"],
                    "status": "stopped"
                }, f)
        except Exception:
            pass
        stopped_summary = {
            "run_id": RUN_ID,
            "output_dir": OUTPUT_DIR,
            "finalized_count": finalized_count,
            "fused_success": stats["fused_success"],
            "no_plate": stats["no_plate"],
            "status": "stopped",
        }
        if progress_callback:
            try:
                progress_callback({"type": "stopped", "data": stopped_summary})
            except Exception:
                pass
        return stopped_summary

    logger.info("Ingestion complete. Flushing vehicles still active at stream end...")

    # FIX: previously any vehicle still ACTIVE when the video ended was
    # silently dropped — never finalized, never dispatched, never OCR'd.
    t0 = time.perf_counter()
    for buf in buffering.flush_all():
        fv = finalization.process(buf)
        if fv is None:
            continue
        finalized_count += 1
        job_creator.dispatch(fv)
    timings["flush_dispatch_s"] = round(time.perf_counter() - t0, 4)

    logger.info("Waiting for worker pool to finish %d queued jobs...",
                processing_queue.qsize())
    t0 = time.perf_counter()
    processing_queue.join()
    worker_pool.shutdown()

    stop_event.set()
    consumer_thread.join(timeout=30)
    timings["worker_drain_s"] = round(time.perf_counter() - t0, 4)

    logger.info(
        "Pipeline complete — finalized=%d fused_success=%d no_plate=%d",
        finalized_count, stats["fused_success"], stats["no_plate"],
    )

    # ── Stage 8 Post-Processing: Plate-Guided Trajectory Stitching ──────────
    t0 = time.perf_counter()
    stitched_rows, alias_map = DatabaseAnalyticsStage.stitch_fragmented_rows(rows, max_frame_gap=300)
    if alias_map:
        logger.info("Stitched %d fragmented track segments: %s", len(alias_map), alias_map)
        # Apply alias map to raw_rows so video and visualizers show unified vehicle IDs
        stitched_raw_rows = []
        for r in raw_rows:
            r_copy = dict(r)
            tid = int(float(r_copy["car_id"]))
            if tid in alias_map:
                r_copy["car_id"] = alias_map[tid]
            stitched_raw_rows.append(r_copy)
        raw_rows = stitched_raw_rows
    else:
        stitched_rows = rows

    # ── Write rich CSV (fully-validated fused plates only) ──────────────────
    stitched_rows.sort(key=lambda r: (int(r["frame_nmr"]), int(float(r["car_id"]))))
    with open(RICH_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_RICH_FIELDS)
        writer.writeheader()
        writer.writerows(stitched_rows)
    logger.info("Rich CSV saved -> %s (%d rows)", RICH_CSV_PATH, len(stitched_rows))

    # ── Write raw detections CSV (every real detection, any track) ──────────
    raw_rows.sort(key=lambda r: (int(r["frame_nmr"]), int(float(r["car_id"]))))
    with open(RAW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_RICH_FIELDS)
        writer.writeheader()
        writer.writerows(raw_rows)
    logger.info("Raw detections CSV saved -> %s (%d rows)", RAW_CSV_PATH, len(raw_rows))
    timings["postprocess_stitch_csv_s"] = round(time.perf_counter() - t0, 4)

    # ── Stage 8: analytics report ───────────────────────────────────────────
    t0 = time.perf_counter()
    report_path = db.generate_report(run_id=RUN_ID, output_dir=OUTPUT_DIR)
    if report_path:
        logger.info("Analytics -> %s", report_path)
    db.close()
    timings["stage8_report_s"] = round(time.perf_counter() - t0, 4)

    # ── High-Confidence Final Outputs Export ──────────────────────────────────
    t0_final_export = time.perf_counter()
    final_outputs_csv = os.path.join(OUTPUT_DIR, "Final_outputs.csv")
    final_outputs_md  = os.path.join(OUTPUT_DIR, "Final_outputs.md")
    
    # Calculate video FPS for timestamp calculation
    try:
        cap = cv2.VideoCapture(active_video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
    except Exception:
        fps = 30.0

    # Group stitched detections by car_id to get highest confidence entry per vehicle
    high_conf_outputs = []
    if stitched_rows:
        df_stitched = pd.DataFrame(stitched_rows)
        for car_id, group in df_stitched.groupby("car_id"):
            best_row = group.sort_values(by="license_number_score", ascending=False).iloc[0]
            conf_val = float(best_row["license_number_score"])
            if conf_val >= config.FINAL_OUTPUT_CONF_THRESHOLD:
                f_idx = int(best_row["frame_nmr"])
                plate_txt = str(best_row["license_number"])
                sec = f_idx / fps
                ts = f"{int(sec//3600):02d}:{int((sec%3600)//60):02d}:{sec%60:06.3f}"
                
                # Check for existing crop images across high_conf and standard crops
                context_f = ""
                plate_f = ""
                for cand_dir in [high_conf_crops_dir, crops_dir]:
                    if not os.path.exists(cand_dir):
                        continue
                    c_cand = os.path.join(cand_dir, f"track_{int(car_id):03d}_frame_{f_idx:04d}_context.png")
                    p_cand = os.path.join(cand_dir, f"track_{int(car_id):03d}_frame_{f_idx:04d}_plate.png")
                    if not context_f and os.path.exists(c_cand):
                        context_f = c_cand
                    if not plate_f and os.path.exists(p_cand):
                        plate_f = p_cand

                # Fallback search if exact frame wasn't the crop frame
                from pathlib import Path
                if not context_f or not os.path.exists(context_f):
                    for cand_dir in [high_conf_crops_dir, crops_dir]:
                        if os.path.exists(cand_dir):
                            matches = list(Path(cand_dir).glob(f"track_{int(car_id):03d}_frame_*_context.png"))
                            if matches:
                                context_f = str(matches[0])
                                break
                if not plate_f or not os.path.exists(plate_f):
                    for cand_dir in [high_conf_crops_dir, crops_dir]:
                        if os.path.exists(cand_dir):
                            matches = list(Path(cand_dir).glob(f"track_{int(car_id):03d}_frame_*_plate*.png"))
                            if matches:
                                plate_f = str(matches[0])
                                break

                if not context_f:
                    context_f = os.path.join(crops_dir, f"track_{int(car_id):03d}_frame_{f_idx:04d}_context.png")
                if not plate_f:
                    plate_f = os.path.join(crops_dir, f"track_{int(car_id):03d}_frame_{f_idx:04d}_plate.png")
                
                resolved_ctx = _portable_relpath(context_f, config.PROJECT_ROOT)
                resolved_plate = _portable_relpath(plate_f, config.PROJECT_ROOT)
                high_conf_outputs.append({
                    "Track_ID":                  int(car_id),
                    "License_Plate":             plate_txt,
                    "Confidence":                f"{conf_val:.4f}",
                    "Timestamp":                 ts,
                    "Frame_Number":              f_idx,
                    "Context_Image_Path":        resolved_ctx,
                    "Plate_Crop_Path":           resolved_plate,
                    "Plate_Bilateral_Path":      resolved_plate,
                })

    high_conf_outputs.sort(key=lambda x: (x["Frame_Number"], x["Track_ID"]))

    # Write Final_outputs.csv
    if high_conf_outputs:
        with open(final_outputs_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(high_conf_outputs[0].keys()))
            writer.writeheader()
            writer.writerows(high_conf_outputs)
        logger.info("High-confidence Final Outputs CSV saved -> %s (%d vehicles)", final_outputs_csv, len(high_conf_outputs))

        # Write easy-to-read Final_outputs.md
        with open(final_outputs_md, "w", encoding="utf-8") as f:
            f.write(f"# High-Confidence License Plate Outputs — Run {RUN_ID}\n\n")
            f.write(f"**Confidence Threshold:** $\\ge {config.FINAL_OUTPUT_CONF_THRESHOLD:.2f}$ | **Total Verified Vehicles:** {len(high_conf_outputs)}\n\n")
            f.write("| Track ID | License Plate | Confidence | Timestamp | Frame | Context Image | Plate Crop |\n")
            f.write("| :---: | :---: | :---: | :---: | :---: | :--- | :--- |\n")
            for item in high_conf_outputs:
                ctx_abs = os.path.join(config.PROJECT_ROOT, item['Context_Image_Path']) if not os.path.isabs(item['Context_Image_Path']) else item['Context_Image_Path']
                plt_abs = os.path.join(config.PROJECT_ROOT, item['Plate_Bilateral_Path']) if not os.path.isabs(item['Plate_Bilateral_Path']) else item['Plate_Bilateral_Path']
                ctx_link = f"[View Context ROI]({_portable_relpath(ctx_abs, OUTPUT_DIR)})"
                plate_link = f"[View Plate]({_portable_relpath(plt_abs, OUTPUT_DIR)})"
                f.write(f"| **{item['Track_ID']}** | `{item['License_Plate']}` | **{item['Confidence']}** | `{item['Timestamp']}` | {item['Frame_Number']} | {ctx_link} | {plate_link} |\n")
        logger.info("Human-readable Final Outputs MD saved -> %s", final_outputs_md)
    timings["final_outputs_export_s"] = round(time.perf_counter() - t0_final_export, 4)

    # ── Stage 9: interpolation (of the validated/fused CSV only) ─────────────
    t0 = time.perf_counter()
    interpolated_csv = None
    try:
        interpolated_csv = interpolate_csv(RICH_CSV_PATH)
        logger.info("Interpolated CSV -> %s", interpolated_csv)
    except Exception:
        logger.exception("Stage 9 (interpolation) failed")
    timings["stage9_interpolation_s"] = round(time.perf_counter() - t0, 4)

    # ── Stage 10: annotated video ────────────────────────────────────────────
    # if raw_rows:
    #     try:
    #         out = render_annotated_video(RAW_CSV_PATH, config.VIDEO_SOURCE, ANNOTATED_VIDEO)
    #         if out:
    #             logger.info("Annotated video -> %s", out)
    #     except Exception:
    #         logger.exception("Stage 10 (visualization) failed")
    # else:
    #     logger.warning("No raw detections at all — skipping Stage 10 video render")

    unique_plates = {row["license_number"] for row in rows}
    print("\n" + "=" * 60)
    print(f"  PIPELINE COMPLETE — {RUN_ID}")
    print("=" * 60)
    print(f"  Vehicles finalized      : {finalized_count}")
    print(f"  Valid fused plates      : {stats['fused_success']}")
    print(f"  No-plate vehicles       : {stats['no_plate']}")
    print(f"  Unique plate texts      : {len(unique_plates)}")
    print(f"  Raw detection boxes     : {len(raw_rows)}  (drawn in video regardless of OCR validity)")
    print(f"  Rich CSV                : {RICH_CSV_PATH}")
    print(f"  Raw detections CSV      : {RAW_CSV_PATH}")
    print(f"  DB                      : {DB_PATH}")
    print("=" * 60)

    try:
        status_path = os.path.join(OUTPUT_DIR, "status.json")
        if os.path.exists(status_path):
            with open(status_path, "r") as f:
                status_dict = json.load(f)
        else:
            status_dict = {}
        status_dict.update({
            "frame_idx": ingestion.total_frames,
            "total_frames": total_frames,
            "active_count": 0,
            "finalized_count": finalized_count,
            "fused_success": stats["fused_success"],
            "no_plate": stats["no_plate"],
            "status": "complete",
        })
        with open(status_path, "w") as f:
            json.dump(status_dict, f)
    except Exception:
        pass

    timings["total_runtime_s"] = round(time.perf_counter() - t_run0, 4)
    for k in (
        "ingest_wait_s",
        "stage2_vehicle_track_s",
        "stage2_5_plate_detect_s",
        "stage2_plus_2_5_wall_s",
        "stage3_buffering_s",
        "stage4_5_finalize_dispatch_s",
        "telemetry_status_io_s",
        "consumer_fusion_db_s",
        "consumer_periodic_io_s",
    ):
        timings[k] = round(timings[k], 4)
    timings.update(worker_pool.timing_summary())

    try:
        with open(os.path.join(OUTPUT_DIR, "timings.json"), "w", encoding="utf-8") as f:
            json.dump(timings, f, indent=2)
    except Exception:
        pass

    result_summary = {
        "run_id": RUN_ID,
        "output_dir": OUTPUT_DIR,
        "frames_processed": ingestion.total_frames,
        "finalized_count": finalized_count,
        "fused_success": stats["fused_success"],
        "no_plate": stats["no_plate"],
        "unique_plates": len(unique_plates),
        "status": "complete",
        "rich_csv": RICH_CSV_PATH,
        "raw_csv": RAW_CSV_PATH,
        "timings": timings,
    }
    if progress_callback:
        try:
            progress_callback({"type": "complete", "data": result_summary})
        except Exception:
            pass

    return result_summary


if __name__ == "__main__":
    run()

