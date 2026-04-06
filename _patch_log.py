p = __file__.replace("_patch_log.py", "extract_limu_pose_json.py")
with open(p, encoding="utf-8") as f:
    s = f.read()
old = """    print(f\"Ultralytics predict device: {device}\")


def natural_sort_key"""
new = """    print(f\"Ultralytics predict device: {device}\")
    if not torch.cuda.is_available():
        print(
            \"Tip: This Python build has no CUDA. In env yolo11pose, install GPU PyTorch from \"
            \"https://pytorch.org/get-started/locally/ (then re-run).\"
        )


def natural_sort_key"""
if old not in s:
    raise SystemExit("old block not found")
with open(p, "w", encoding="utf-8", newline="\n") as f:
    f.write(s.replace(old, new, 1))
print("patched")
