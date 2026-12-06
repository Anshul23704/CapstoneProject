"""Quick, low-code end-to-end runtime benchmark for the ALPR pipeline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

import config
import main_pipeline


def _video_fps(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return float(fps) if fps > 0 else 30.0


def _print_timings(timings: dict, frames: int, total_elapsed: float) -> None:
    if not timings:
        return

    denom = max(timings.get("total_runtime_s") or total_elapsed, 1e-9)
    n_frames = max(frames, 1)

    s2_s = timings.get("stage2_vehicle_track_s", 0.0)
    s25_s = timings.get("stage2_5_plate_detect_s", 0.0)
    pair_wall_s = timings.get("stage2_plus_2_5_wall_s") or (s2_s + s25_s)
    overlap_saved_s = max(0.0, (s2_s + s25_s) - pair_wall_s)

    print("\n" + "=" * 72)
    print("  GRANULAR STAGE TIMING BREAKDOWN (Main Thread)")
    print("=" * 72)
    rows = [
        ("Startup: Vehicle Model", timings.get("startup_vehicle_model_s", 0.0)),
        ("Startup: Plate Model", timings.get("startup_plate_model_s", 0.0)),
        ("Startup: TrOCR Workers", timings.get("startup_trocr_workers_s", 0.0)),
        ("Startup: Stages & DB", timings.get("startup_other_s", 0.0)),
        ("Stage 1: Ingest Wait", timings.get("ingest_wait_s", 0.0)),
        ("Stage 2+2.5 Wall (Combined)", pair_wall_s),
        ("Stage 3: Active Buffering", timings.get("stage3_buffering_s", 0.0)),
        ("Stage 4+5: Finalize+Dispatch", timings.get("stage4_5_finalize_dispatch_s", 0.0)),
        ("Telemetry & status.json I/O", timings.get("telemetry_status_io_s", 0.0)),
        ("End-of-Stream Flush+Dispatch", timings.get("flush_dispatch_s", 0.0)),
        ("Worker+Consumer Drain Wait", timings.get("worker_drain_s", 0.0)),
        ("Stage 8: Stitch+Rich/Raw CSV", timings.get("postprocess_stitch_csv_s", 0.0)),
        ("Stage 8: Analytics Report", timings.get("stage8_report_s", 0.0)),
        ("Final Outputs CSV/MD Export", timings.get("final_outputs_export_s", 0.0)),
        ("Stage 9: Trajectory Interp", timings.get("stage9_interpolation_s", 0.0)),
    ]
    for label, sec in rows:
        pct = (sec / denom) * 100.0
        ms_frame = (sec / n_frames) * 1000.0
        print(f"  {label:<28s} : {sec:7.2f}s ({pct:5.1f}%) | {ms_frame:6.2f} ms/frame")

    calls = timings.get("plate_detect_calls", 0)
    skipped = timings.get("plate_detect_skipped", 0)
    print(f"    -> Stage 2 thread          : {s2_s:7.2f}s ({s2_s / n_frames * 1000:6.2f} ms/frame)")
    print(f"    -> Stage 2.5 thread        : {s25_s:7.2f}s ({s25_s / n_frames * 1000:6.2f} ms/frame)")
    print(f"    -> Concurrency overlap     : {overlap_saved_s:7.2f}s saved")
    print(f"  Plate detect calls / skipped : {calls} / {skipped}")

    jobs = max(timings.get("jobs_processed", 0), 1)
    crops = max(timings.get("ocr_crops", 0), 1)
    batches = timings.get("ocr_batches", 0)
    print("-" * 72)
    print("  ASYNC STAGE 6/7 WORKER & CONSUMER BREAKDOWN (Overlapped with Main)")
    print("-" * 72)
    print(f"  Jobs / OCR Batches / Crops   : {timings.get('jobs_processed', 0)} / {batches} / {timings.get('ocr_crops', 0)}")
    w_prep = timings.get("worker_prep_s", 0.0)
    w_ocr = timings.get("worker_ocr_s", 0.0)
    w_post = timings.get("worker_post_crop_s", 0.0)
    c_fus = timings.get("consumer_fusion_db_s", 0.0)
    c_io = timings.get("consumer_periodic_io_s", 0.0)
    print(f"  Stage 6 Prep (Crop+Edge)     : {w_prep:7.2f}s | {w_prep / jobs * 1000:6.2f} ms/job")
    print(f"  Stage 6 TrOCR Inference      : {w_ocr:7.2f}s | {w_ocr / crops * 1000:6.2f} ms/crop ({w_ocr / max(batches, 1) * 1000:6.2f} ms/batch)")
    print(f"  Stage 6 Post+PNG Crop Save   : {w_post:7.2f}s | {w_post / jobs * 1000:6.2f} ms/job")
    print(f"  Stage 7+8 Consumer Fusion/DB : {c_fus:7.2f}s | {c_io:6.2f}s periodic export")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure total end-to-end ALPR pipeline runtime.")
    parser.add_argument("--video", default=None, help="Path to video (defaults to config.VIDEO_SOURCE).")
    parser.add_argument("--frames", type=int, default=None, help="Optional frame cap for quick smoke benchmarks.")
    parser.add_argument("--eval", action="store_true", help="Run evaluation/compare_plates.py if ground truth exists.")
    args = parser.parse_args()

    video = args.video or config.VIDEO_SOURCE
    fps = _video_fps(video)

    t0 = time.perf_counter()
    summary = main_pipeline.run(video_source=video, max_frames=args.frames)
    elapsed = time.perf_counter() - t0

    frames = summary.get("frames_processed", 0)
    video_sec = frames / fps if fps > 0 else 0.0
    proc_fps = frames / elapsed if elapsed > 0 else 0.0
    rtf = (elapsed / video_sec) if video_sec > 0 else 0.0

    print("\n" + "=" * 60)
    print("  TOTAL RUNTIME BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"  Device           : {config.DEVICE}")
    print(f"  Video            : {Path(video).name}")
    print(f"  Frames Processed : {frames} ({video_sec:.2f}s @ {fps:.1f} FPS)")
    print(f"  Total Runtime    : {elapsed:.2f}s")
    print(f"  Throughput       : {proc_fps:.2f} FPS (RTF: {rtf:.2f}x)")
    print(f"  Vehicles / Plates: {summary.get('finalized_count', 0)} finalized | "
          f"{summary.get('fused_success', 0)} valid | {summary.get('unique_plates', 0)} unique")
    print(f"  Output Dir       : {summary.get('output_dir', '')}")
    print("=" * 60)

    _print_timings(summary.get("timings", {}), frames=frames, total_elapsed=elapsed)

    if args.eval:
        from evaluation.compare_plates import compare_plates, load_actual_plates, load_predictions
        actual_dir = Path(config.PROJECT_ROOT) / "evaluation" / "ActualPlates"
        try:
            actual, _ = load_actual_plates(Path(video).stem, actual_dir)
            preds = load_predictions(Path(summary["output_dir"]))
            res = compare_plates(actual, preds)
            print(f"  Eval Exact: {res['exact_accuracy']:.1f}% ({res['exact_count']}/{res['total']}) | "
                  f"Char Acc: {res['char_accuracy']:.1f}%")
        except Exception as exc:
            print(f"  Eval skipped: {exc}")


if __name__ == "__main__":
    main()
