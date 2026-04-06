from pathlib import Path

p = Path(__file__).resolve().parent / "extract_limu_pose_json.py"
s = p.read_text(encoding="utf-8")
old = """import cv2
import numpy as np
import torch
from ultralytics import YOLO"""
new = """import cv2
import numpy as np
import torch


def _require_stdlib_lzma() -> None:
    \"\"\"Ultralytics -> torchvision imports lzma; broken conda Python often lacks _lzma.pyd.\"\"\"
    try:
        import lzma  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "Cannot import the standard library lzma module (needed by torchvision/ultralytics).\\n"
            "Your conda Python build is missing or cannot load _lzma (common after mixed pip/conda).\\n\\n"
            "Try:\\n"
            "  conda activate yolo11pose\\n"
            "  conda install -n yolo11pose -c conda-forge xz python=3.11 --force-reinstall\\n"
            "  If still broken, recreate the env and reinstall PyTorch (CUDA) + ultralytics + opencv.\\n\\n"
            f"Original error: {e}"
        ) from e


_require_stdlib_lzma()
from ultralytics import YOLO"""
if old not in s:
    raise SystemExit("anchor not found")
p.write_text(s.replace(old, new, 1), encoding="utf-8", newline="\n")
print("ok")
