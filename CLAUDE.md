# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

This project extracts human pose keypoints from action-recognition videos using YOLO11 pose estimation and stores them in a LIMU-compatible JSON format for downstream classification tasks.

## Environment Setup

Use the `yolo11pose` conda environment (Python 3.11 with `xz`/lzma support to avoid `_lzma.pyd` errors):

```bash
conda env create -f environment.yml
conda activate yolo11pose
# Install CUDA PyTorch from https://pytorch.org/get-started/locally/
pip install ultralytics opencv-python
```

If you see `_lzma` / `lzma` import errors, run:
```bash
conda install -n yolo11pose -c conda-forge xz python=3.11 --force-reinstall
```

## Key Commands

**Verify GPU and YOLO setup:**
```bash
conda run -n yolo11pose python test_gpu_yolo_pose.py
conda run -n yolo11pose python test_gpu_yolo_pose.py --torch-only  # skip Ultralytics/PIL
```

**Extract pose keypoints from videos:**
```bash
conda run -n yolo11pose python extract_limu_pose_json.py \
  --dataset-root dataset \
  --output-root LIMU_json \
  --weights yolo11n-pose.pt \
  --train-count 8 --test-count 2  # adjust to match mp4 count per class
```

Key flags for `extract_limu_pose_json.py`:
- `--device auto|0|cpu` — GPU 0 by default when CUDA available
- `--target-fps 10.0` — downsample source video to ~this FPS before windowing
- `--frames-per-seq 150` — exact frame count per clip after resample/pad
- `--kp-conf 0.1` — keypoints below this confidence become JSON `null`
- `--combined-json PATH` — also write one merged JSON across all classes

## Architecture

### Data flow

```
dataset/<class>/*.mp4
    └─ YOLO11 pose inference (stream, stride by FPS ratio)
        └─ frame_to_68_normalized()   # 68 floats per frame: COCO joints 0-16, 2 people
            └─ resample_sequence_to_length()  # trim/pad to --frames-per-seq
                └─ LIMU_json/<class>/<class>_{train,test}.json
```

### JSON schema

```json
{"index": "01", "data": [sequence, ...]}
```

- `sequence[t][k]` = frame `t`, keypoint slot `k`
- 68 values per frame: for each COCO joint `j` (0–16): `p1_x, p1_y, p2_x, p2_y`
- Coordinates are normalized to `[0, 1]` (x/W, y/H); missing/low-confidence → JSON `null`
- Persons are ordered left-to-right by bounding-box center-x; top-2 by confidence

### Output directories

| Directory | Contents |
|---|---|
| `LIMU_json/` | Raw extraction output |
| `LIMU_json_processed/` | Post-processed version |
| `LIMU_json_th01/` | Extraction with `--kp-conf 0.1` threshold |
| `LIMU_smoke_aug/` | Smoke-augmented train splits |

### Dataset

9 action classes under `dataset/`: `handclap`, `handover`, `handshake`, `hug`, `kick`, `pull`, `punch`, `push`, `touch`. Currently 10 mp4s per class; `--train-count + --test-count` must equal the mp4 count.

### Patch scripts

`_patch_log.py` and `_patch_lzma_check.py` are one-shot string-patch scripts that were used to add features to `extract_limu_pose_json.py` in-place. They are not part of normal workflow and should not be re-run.

### RULES
Never edit or delete previously made json files, mp4 files, folder containing mp4 files under no circumstances