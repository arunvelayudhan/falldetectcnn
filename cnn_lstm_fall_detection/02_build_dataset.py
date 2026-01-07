import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

FRAMES_ROOT = "data/frames"
OUT_DIR = "data/npy_dataset"

IMG_SIZE = (112, 112)   # resize all frames to this size
SEQ_LEN = 20            # number of frames per clip
STEP = 5                # sliding window stride between clips


# This script will create:
# data/npy_dataset/
#   X_train.npy, y_train.npy
#   X_val.npy,   y_val.npy
#   X_test.npy,  y_test.npy


def load_video_frames_as_array(video_dir: str) -> np.ndarray:
    """Load all frames from one sequence folder into a numpy array."""
    frame_files = sorted(
        [f for f in os.listdir(video_dir)
         if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    )

    frames = []
    for f in frame_files:
        img_path = os.path.join(video_dir, f)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, IMG_SIZE)
        img = img.astype("float32") / 255.0
        frames.append(img)

    return np.array(frames)  # (num_frames, H, W, C)


def build_sequences_for_class(class_name: str, label: int):
    """Create (clips, labels) arrays for one class (fall / non_fall)."""
    class_dir = os.path.join(FRAMES_ROOT, class_name)
    sequences = []
    labels = []

    if not os.path.isdir(class_dir):
        print(f"[WARN] Missing folder: {class_dir}")
        return np.array(sequences), np.array(labels)

    for video_name in os.listdir(class_dir):
        video_dir = os.path.join(class_dir, video_name)
        if not os.path.isdir(video_dir):
            continue

        frames = load_video_frames_as_array(video_dir)
        num_frames = frames.shape[0]
        if num_frames < SEQ_LEN:
            continue

        # Sliding window to build clips of length SEQ_LEN
        for start in range(0, num_frames - SEQ_LEN + 1, STEP):
            end = start + SEQ_LEN
            clip = frames[start:end]          # (SEQ_LEN, H, W, C)
            sequences.append(clip)
            labels.append(label)

    return np.array(sequences), np.array(labels)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # fall = 1, non_fall = 0
    X_fall, y_fall = build_sequences_for_class("fall", 1)
    X_nonfall, y_nonfall = build_sequences_for_class("non_fall", 0)

    if len(X_fall) == 0 or len(X_nonfall) == 0:
        print("[ERROR] Not enough data. Check that frames are grouped correctly.")
        print("X_fall:", X_fall.shape, "X_nonfall:", X_nonfall.shape)
        return

    X = np.concatenate([X_fall, X_nonfall], axis=0)
    y = np.concatenate([y_fall, y_nonfall], axis=0)

    print(f"[INFO] Total clips: {X.shape[0]}, labels: {y.shape[0]}")

    # train / val / test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    np.save(os.path.join(OUT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUT_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(OUT_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(OUT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(OUT_DIR, "y_test.npy"), y_test)

    print("[INFO] Saved dataset to", OUT_DIR)
    print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)


if __name__ == "__main__":
    main()
