"""
Smoke test: verify PyTorch CUDA and YOLO11 pose inference device.
Does not read or write anything under LIMU_json/.

Use --torch-only if Pillow (PIL._imaging) is broken but you only need to verify CUDA.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def run_torch_only() -> int:
    """No Ultralytics / Pillow — only PyTorch + CUDA."""
    print("=== PyTorch CUDA check (no YOLO / PIL) ===")
    print(f"PyTorch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("FAIL: CUDA not available in this Python.", file=sys.stderr)
        return 1
    print(f"Device 0: {torch.cuda.get_device_name(0)}")
    try:
        a = torch.randn(512, 512, device="cuda")
        b = a @ a
        b.sum().item()
    except Exception as e:
        print(f"FAIL: GPU compute error: {e}", file=sys.stderr)
        return 2
    print("OK: tensor matmul on GPU completed")
    print("=== PASS (torch-only) ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU smoke test for YOLO pose")
    parser.add_argument(
        "--torch-only",
        action="store_true",
        help="Skip Ultralytics/Pillow; only verify PyTorch can use CUDA",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parent / "yolo11n-pose.pt",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parent / "bus.jpg",
        help="Single image for one predict() call (default: bus.jpg next to this script)",
    )
    args = parser.parse_args()

    if args.torch_only:
        return run_torch_only()

    from ultralytics import YOLO

    print("=== YOLO11 pose GPU check ===")
    print(f"PyTorch: {torch.__version__}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device 0: {torch.cuda.get_device_name(0)}")

    if not args.weights.is_file():
        print(f"ERROR: weights not found: {args.weights}", file=sys.stderr)
        return 1
    if not args.source.is_file():
        print(f"ERROR: source image not found: {args.source}", file=sys.stderr)
        return 1

    device: str | int = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using predict(device={device!r})")

    model = YOLO(str(args.weights))
    if device != "cpu":
        model.to(device)

    results = model.predict(
        source=str(args.source),
        verbose=False,
        imgsz=640,
        device=device,
    )
    p = results[0] if isinstance(results, list) else next(iter(results))

    try:
        first = next(model.model.parameters())
        param_dev = str(first.device)
    except StopIteration:
        param_dev = "unknown"
    print(f"First model parameter device: {param_dev}")

    if p.boxes is not None and len(p.boxes):
        print(f"OK: got {len(p.boxes)} detection(s) on {args.source.name}")
    else:
        print(f"OK: predict finished (0 detections) on {args.source.name}")

    want_cuda = torch.cuda.is_available()
    if want_cuda and not str(param_dev).startswith("cuda"):
        print("FAIL: CUDA is available but model parameters are not on a CUDA device.", file=sys.stderr)
        return 2

    print("=== PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
