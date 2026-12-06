"""
export_models.py — Export YOLO vehicle & plate detectors to platform-accelerated formats.

Target format matrix:
  - macOS Apple Silicon (MPS)            : CoreML FP16 (.mlpackage)
  - Windows / Linux without NVIDIA GPU   : ONNX (.onnx) [and optional OpenVINO]
  - Windows / Linux with NVIDIA GPU      : TensorRT FP16 (.engine) — must be built
                                           directly on the target NVIDIA machine

Usage:
  python export_models.py                     # Auto-detect formats for current OS/GPU
  python export_models.py --targets coreml onnx
  python export_models.py --targets engine    # Run on Windows/Linux NVIDIA GPU
  python export_models.py --force             # Re-export even if artifacts exist
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

import config


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _default_targets() -> list[str]:
    if sys.platform == "darwin":
        targets = ["coreml", "onnx"]
    elif torch.cuda.is_available():
        targets = ["engine", "onnx"]
    else:
        targets = ["onnx"]
        if _has_pkg("openvino"):
            targets.append("openvino")
    return targets


def _expected_artifact(pt_path: Path, fmt: str) -> Path:
    stem = pt_path.with_suffix("")
    if fmt == "coreml":
        return Path(f"{stem}.mlpackage")
    if fmt == "onnx":
        return Path(f"{stem}.onnx")
    if fmt == "engine":
        return Path(f"{stem}.engine")
    if fmt == "openvino":
        return Path(f"{stem}_openvino_model")
    raise ValueError(f"Unsupported format: {fmt}")


def _export_one(
    src_pt: Path,
    out_stem_pt: Path,
    imgsz: int | tuple[int, int],
    fmt: str,
    force: bool,
) -> Path | None:
    if not src_pt.exists():
        raise FileNotFoundError(f"Base PyTorch checkpoint not found: {src_pt}")

    out_path = _expected_artifact(out_stem_pt, fmt)
    if out_path.exists() and not force:
        print(f"  [SKIP] {out_path.name} already exists (use --force to overwrite)")
        return out_path

    if fmt == "coreml" and sys.platform != "darwin":
        print(f"  [SKIP] CoreML export requires macOS (skipping {out_path.name})")
        return None
    if fmt == "engine" and not torch.cuda.is_available():
        print(
            f"  [SKIP] TensorRT (.engine) for {out_path.name} cannot be compiled on "
            f"{sys.platform}/non-CUDA. Run `python export_models.py --targets engine` "
            f"on the target Windows/Linux NVIDIA machine."
        )
        return None

    print(f"  [EXPORT] {src_pt.name} -> {out_path.name} (imgsz={imgsz})...")
    export_kwargs: dict = {
        "format": fmt,
        "imgsz": imgsz,
    }
    if fmt in ("coreml", "engine"):
        export_kwargs.update(config.yolo_fp16_kwargs())
    if fmt == "engine":
        export_kwargs["device"] = 0
    elif fmt == "onnx":
        export_kwargs["simplify"] = True

    if out_stem_pt == src_pt:
        model = YOLO(str(src_pt), task="detect")
        exported = Path(model.export(**export_kwargs))
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pt = Path(tmpdir) / out_stem_pt.name
            shutil.copy2(src_pt, tmp_pt)
            model = YOLO(str(tmp_pt), task="detect")
            tmp_exported = Path(model.export(**export_kwargs))
            if out_path.exists():
                if out_path.is_dir():
                    shutil.rmtree(out_path)
                else:
                    out_path.unlink()
            shutil.move(str(tmp_exported), str(out_path))
            exported = out_path

    print(f"  [OK]     Saved {exported}")
    return exported


def _smoke_test(artifact: Path, imgsz: int | tuple[int, int]) -> None:
    h, w = imgsz if isinstance(imgsz, tuple) else (imgsz, imgsz)
    dummy = np.zeros((h, w, 3), dtype=np.uint8)
    model = YOLO(str(artifact), task="detect")
    model(dummy, imgsz=imgsz, verbose=False)
    print(f"  [VERIFY] Smoke inference OK: {artifact.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO models to cross-platform accelerated formats.")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        choices=["coreml", "onnx", "engine", "openvino"],
        help="Export targets (defaults to best formats for current OS/hardware).",
    )
    parser.add_argument("--force", action="store_true", help="Re-export existing artifacts.")
    parser.add_argument("--no-verify", action="store_true", help="Skip dummy inference smoke check.")
    args = parser.parse_args()

    targets = args.targets or _default_targets()
    model_dir = Path(config.MODEL_DIR)
    specs = [
        ("Vehicle detector (640)", model_dir / "yolo11m.pt", model_dir / "yolo11m.pt", config.VEHICLE_DETECT_IMGSZ),
        ("Plate detector (1280x1280)", model_dir / "best.pt", model_dir / "best.pt", 1280),
        ("Plate detector road-band (640x1280)", model_dir / "best.pt", model_dir / "best_640x1280.pt", (640, 1280)),
    ]

    print("=" * 68)
    print(f"  YOLO Model Export (OS={sys.platform}, DEVICE={config.DEVICE})")
    print(f"  Targets: {', '.join(targets)}")
    print("=" * 68)

    for label, src_pt, out_stem_pt, imgsz in specs:
        print(f"\n[{label}] {src_pt}")
        for fmt in targets:
            artifact = _export_one(src_pt, out_stem_pt, imgsz, fmt, force=args.force)
            if artifact is not None and not args.no_verify:
                try:
                    _smoke_test(artifact, imgsz)
                except Exception as exc:
                    print(f"  [WARN]   Smoke test skipped/failed for {artifact.name}: {exc}")

    print("\nDone. config.py will automatically select the fastest available artifact.")


if __name__ == "__main__":
    main()
