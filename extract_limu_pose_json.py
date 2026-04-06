"""
Extract YOLO11 pose keypoints from videos into LIMU_json (train/test JSON per move).

Schema (matches LIMU_json_processed style):
  {"index": "01", "data": [ sequence, sequence, ... ]}
where each **sequence** is exactly ``FRAMES_PER_SEQ`` frames (default 30), and each **frame**
is 68 values: joint-interleaved COCO 0-16 for two people,
``p1_x, p1_y, p2_x, p2_y`` per joint. Coordinates are normalized x/W, y/H in [0, 1] when present.
**Missing / low-confidence keypoints use JSON null** (not 0).

``data`` is a **single list of clip sequences** (no extra video batching level): ``data[i][t][k]`` =
sequence ``i``, frame ``t``, keypoint slot ``k``.

Downsampling: stride from source FPS to ~``--target-fps``, then each clip is resampled or
padded to exactly ``--frames-per-seq`` frames.

GPU: use conda env with CUDA PyTorch, e.g. ``conda run -n yolo11pose python extract_limu_pose_json.py``
or ``.\\run_extract_limu.ps1``. Default ``--device auto`` uses GPU 0 when ``torch.cuda.is_available()``.

If you see ``_lzma`` / ``lzma`` DLL errors, see ``_require_stdlib_lzma()`` message or ``environment.yml`` in this folder.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _require_stdlib_lzma() -> None:
    """Ultralytics pulls torchvision, which imports lzma; broken conda Python often lacks _lzma.pyd."""
    try:
        import lzma  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "Cannot import the standard library 'lzma' module (needed by torchvision/ultralytics).\n"
            "Your conda Python build is missing or cannot load _lzma (common after mixed pip/conda installs).\n\n"
            "Try, in order:\n"
            "  1) conda activate yolo11pose\n"
            "  2) conda install -n yolo11pose -c conda-forge xz python=3.11 --force-reinstall\n"
            "  3) If it still fails: conda remove -n yolo11pose --all\n"
            "     then: conda create -n yolo11pose python=3.11 xz pillow -c conda-forge\n"
            "     then install PyTorch with CUDA from pytorch.org, then: pip install ultralytics opencv-python\n\n"
            f"Original error: {e}"
        ) from e


_require_stdlib_lzma()

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Default output temporal rate (downsample decoded frames to ~this FPS).
DEFAULT_TARGET_FPS = 10.0
# Default frames per clip after resample/pad (LIMU_json_processed uses 30).
DEFAULT_FRAMES_PER_SEQ = 150


def resolve_device(device: str | None) -> str | int:
    """Pick inference device; default GPU 0 when CUDA is available."""
    if device is None or str(device).lower() == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    d = str(device).strip().lower()
    if d in ("gpu", "cuda"):
        return 0
    if d in ("0", "1", "2", "3"):
        return int(d)
    if d == "cpu":
        return "cpu"
    if d.startswith("cuda"):
        return str(device).strip()
    return str(device).strip()


def log_device(device: str | int) -> None:
    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"Ultralytics predict device: {device}")
    if not torch.cuda.is_available():
        print(
            "Tip: This Python build has no CUDA. In env yolo11pose, install GPU PyTorch from "
            "https://pytorch.org/get-started/locally/ (then re-run)."
        )


def natural_sort_key(path: Path) -> tuple:
    stem = path.stem
    parts = re.split(r"(\d+)", stem)
    key = []
    for p in parts:
        if p.isdigit():
            key.append(int(p))
        else:
            key.append(p.lower())
    return tuple(key)


FrameKeypointList = list[float | None]


def frame_to_68_normalized(
    result,
    kp_conf_thres: float = 0.0,
    clip: bool = True,
) -> FrameKeypointList:
    """Build 68-length list: per joint j, p1_x, p1_y, p2_x, p2_y (COCO 0-16); missing -> None (JSON null)."""
    h, w = result.orig_shape
    p1: list[list[float | None]] = [[None, None] for _ in range(17)]
    p2: list[list[float | None]] = [[None, None] for _ in range(17)]
    if result.boxes is None or len(result.boxes) == 0:
        return [None] * 68
    if result.keypoints is None:
        return [None] * 68

    xyxy = result.boxes.xyxy.cpu().numpy()
    box_conf = result.boxes.conf.cpu().numpy()
    kp_xy = result.keypoints.xy.cpu().numpy()
    kp_conf = result.keypoints.conf
    if kp_conf is not None:
        kp_conf = kp_conf.cpu().numpy()
    else:
        kp_conf = np.ones((kp_xy.shape[0], kp_xy.shape[1]), dtype=np.float32)

    n = xyxy.shape[0]
    order = np.argsort(-box_conf)
    top = order[: min(2, n)]
    centers_x = (xyxy[top, 0] + xyxy[top, 2]) * 0.5
    top = top[np.argsort(centers_x)]

    persons: list[list[list[float | None]]] = [p1, p2]
    for person_idx, det_i in enumerate(top):
        if person_idx >= 2:
            break
        arr = persons[person_idx]
        for j in range(17):
            x_px, y_px = kp_xy[det_i, j]
            c = float(kp_conf[det_i, j])
            if c < kp_conf_thres:
                continue
            x_n = float(x_px) / float(w)
            y_n = float(y_px) / float(h)
            if clip:
                x_n = max(0.0, min(1.0, x_n))
                y_n = max(0.0, min(1.0, y_n))
            arr[j][0] = x_n
            arr[j][1] = y_n

    out: FrameKeypointList = []
    for j in range(17):
        out.extend([p1[j][0], p1[j][1], p2[j][0], p2[j][1]])
    return out


def null_frame() -> FrameKeypointList:
    return [None] * 68


def resample_sequence_to_length(
    frames: list[FrameKeypointList],
    target_len: int,
) -> list[FrameKeypointList]:
    """Trim (evenly sampled) or pad with null frames so the clip has exactly ``target_len`` frames."""
    if target_len <= 0:
        raise ValueError("target_len must be positive")
    if not frames:
        return [null_frame() for _ in range(target_len)]
    n = len(frames)
    if n >= target_len:
        pos = np.linspace(0, n - 1, target_len)
        out: list[FrameKeypointList] = []
        for p in pos:
            i = int(round(float(p)))
            i = max(0, min(n - 1, i))
            out.append(list(frames[i]))
        return out
    pad = [null_frame() for _ in range(target_len - n)]
    return [list(f) for f in frames] + pad


def video_fps_and_stride(video_path: Path, target_fps: float) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0, 1
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if fps <= 1e-3 or not np.isfinite(fps):
        return 0.0, 1
    stride = max(1, int(round(fps / max(target_fps, 1e-3))))
    return fps, stride


def process_video(
    model: YOLO,
    video_path: Path,
    kp_conf_thres: float,
    imgsz: int,
    device: str | int,
    target_fps: float,
) -> list[FrameKeypointList]:
    src_fps, stride = video_fps_and_stride(video_path, target_fps)
    frames: list[FrameKeypointList] = []
    frame_idx = 0
    for result in model.predict(
        source=str(video_path),
        stream=True,
        verbose=False,
        imgsz=imgsz,
        device=device,
    ):
        if frame_idx % stride == 0:
            frames.append(frame_to_68_normalized(result, kp_conf_thres=kp_conf_thres))
        frame_idx += 1
    print(
        f"  {video_path.name}: src_fps={src_fps:.3f} target_fps={target_fps} stride={stride} "
        f"raw_frames={frame_idx} kept={len(frames)}"
    )
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO11 pose -> LIMU_json train/test splits")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parent / "LIMU_video",
        help="Folder containing one subfolder per move (mp4s inside)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent / "LIMU_json",
        help="Output root (move subfolders created here)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parent / "yolo11n-pose.pt",
        help="YOLO pose weights",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--kp-conf",
        type=float,
        default=0.1,
        help="Per-keypoint conf threshold; below -> JSON null for that coordinate",
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=15,
        help="Training clips per class folder (with --test-count should match mp4 count)",
    )
    parser.add_argument(
        "--test-count",
        type=int,
        default=5,
        help="Test clips per class folder (15+5=20 matches LIMU_json_processed-style splits)",
    )
    parser.add_argument(
        "--frames-per-seq",
        type=int,
        default=DEFAULT_FRAMES_PER_SEQ,
        help="Exact frame count per clip after resample/pad (default 30)",
    )
    parser.add_argument(
        "--json-indent",
        type=int,
        default=2,
        help="Pretty-print JSON with this indent; use 0 for a single line",
    )
    parser.add_argument(
        "--combined-json",
        type=Path,
        default=None,
        help="If set, also write one JSON with all sequences (9×20=180): keys data + sequence_meta",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: auto (GPU 0 if CUDA else cpu), 0, 1, cpu, cuda:0, ...",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=DEFAULT_TARGET_FPS,
        help=f"Downsample to ~this FPS (stride = round(src_fps / target)). Default {DEFAULT_TARGET_FPS}",
    )
    args = parser.parse_args()

    json_kw: dict = {"ensure_ascii": False}
    if args.json_indent > 0:
        json_kw["indent"] = args.json_indent

    move_dirs = sorted([p for p in args.dataset_root.iterdir() if p.is_dir()])
    if not move_dirs:
        raise SystemExit(f"No move folders under {args.dataset_root}")

    device = resolve_device(args.device)
    if args.device.lower() != "cpu" and device != "cpu" and not torch.cuda.is_available():
        print("WARNING: GPU requested but torch.cuda.is_available() is False; using CPU.")
        print("Install a CUDA build of PyTorch in your conda env (e.g. yolo11pose).")
        device = "cpu"
    log_device(device)
    if device != "cpu" and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    model = YOLO(str(args.weights))
    if device != "cpu":
        model.to(device)

    print(f"Target output FPS (downsample): {args.target_fps}")
    print(f"Frames per sequence (fixed): {args.frames_per_seq}")

    combined_data: list[list[FrameKeypointList]] | None = [] if args.combined_json else None
    combined_meta: list[dict[str, str]] | None = [] if args.combined_json else None

    for class_idx, move_dir in enumerate(move_dirs):
        index_str = f"{class_idx + 1:02d}"
        videos = sorted(move_dir.glob("*.mp4"), key=natural_sort_key)
        if len(videos) != args.train_count + args.test_count:
            raise SystemExit(
                f"{move_dir.name}: expected {args.train_count + args.test_count} mp4 files, got {len(videos)}"
            )

        train_seqs: list[list[FrameKeypointList]] = []
        test_seqs: list[list[FrameKeypointList]] = []

        train_videos = videos[: args.train_count]
        test_videos = videos[args.train_count :]

        for v in train_videos:
            raw = process_video(model, v, args.kp_conf, args.imgsz, device, args.target_fps)
            seq = resample_sequence_to_length(raw, args.frames_per_seq)
            train_seqs.append(seq)
            if combined_data is not None and combined_meta is not None:
                combined_data.append(seq)
                combined_meta.append(
                    {
                        "index": index_str,
                        "move": move_dir.name,
                        "split": "train",
                        "video": v.name,
                    }
                )
        for v in test_videos:
            raw = process_video(model, v, args.kp_conf, args.imgsz, device, args.target_fps)
            seq = resample_sequence_to_length(raw, args.frames_per_seq)
            test_seqs.append(seq)
            if combined_data is not None and combined_meta is not None:
                combined_data.append(seq)
                combined_meta.append(
                    {
                        "index": index_str,
                        "move": move_dir.name,
                        "split": "test",
                        "video": v.name,
                    }
                )

        out_dir = args.output_root / move_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        base = move_dir.name

        train_payload = {"index": index_str, "data": train_seqs}
        test_payload = {"index": index_str, "data": test_seqs}

        train_path = out_dir / f"{base}_train.json"
        test_path = out_dir / f"{base}_test.json"

        with open(train_path, "w", encoding="utf-8") as f:
            json.dump(train_payload, f, **json_kw)
        with open(test_path, "w", encoding="utf-8") as f:
            json.dump(test_payload, f, **json_kw)

        print(
            f"{move_dir.name}: wrote {train_path.name} ({len(train_seqs)} seqs), "
            f"{test_path.name} ({len(test_seqs)} seqs), index={index_str}"
        )

    if args.combined_json is not None and combined_data is not None and combined_meta is not None:
        args.combined_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"data": combined_data, "sequence_meta": combined_meta}
        with open(args.combined_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, **json_kw)
        print(f"Combined: wrote {args.combined_json} ({len(combined_data)} sequences)")


if __name__ == "__main__":
    main()
