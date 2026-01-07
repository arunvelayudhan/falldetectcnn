# 01_group_frames_from_png.py

import os
import shutil

RAW_ROOT = "data/raw_videos"   # where your PNGs are now
OUT_ROOT = "data/frames"       # where we will create sequence folders

# Expected current structure (your case):
# data/raw_videos/
#    fall/
#        fall-01-cam1-rgb-099.png
#        fall-01-cam1-rgb-100.png
#        ...
#    non_fall/
#        adl-01-cam1-rgb-001.png
#        ...

# Target structure (for next scripts):
# data/frames/
#    fall/
#        fall-01-cam1-rgb/
#            frame_0099.png
#            frame_0100.png
#            ...
#    non_fall/
#        adl-01-cam1-rgb/
#            frame_0001.png
#            ...


def process_class(cls_name):
    in_dir = os.path.join(RAW_ROOT, cls_name)
    if not os.path.isdir(in_dir):
        print(f"[WARN] Missing folder: {in_dir}")
        return

    for fname in os.listdir(in_dir):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        # Example: fall-01-cam1-rgb-099.png
        prefix_part, idx_part = fname.rsplit("-", 1)   # -> "fall-01-cam1-rgb", "099.png"
        idx_str, ext = os.path.splitext(idx_part)      # -> "099", ".png"

        try:
            idx_int = int(idx_str)
        except ValueError:
            # if last part is not a number, just skip
            print(f"[WARN] Cannot parse frame index from {fname}")
            continue

        seq_id = prefix_part                     # "fall-01-cam1-rgb"
        out_dir = os.path.join(OUT_ROOT, cls_name, seq_id)
        os.makedirs(out_dir, exist_ok=True)

        new_name = f"frame_{idx_int:04d}{ext}"   # "frame_0099.png"
        src_path = os.path.join(in_dir, fname)
        dst_path = os.path.join(out_dir, new_name)

        # copy (or use os.rename to move if you prefer)
        shutil.copy2(src_path, dst_path)

    print(f"[INFO] Finished class: {cls_name}")


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    for cls in ["fall", "non_fall"]:
        process_class(cls)


if __name__ == "__main__":
    main()
