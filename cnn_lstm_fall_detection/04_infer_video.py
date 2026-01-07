import os
import cv2
import numpy as np
import tensorflow as tf

# =========================
# CONFIG
# =========================
MODEL_PATH = "models/cnn_lstm_fall_detection.h5"
IMG_SIZE = (112, 112)
SEQ_LEN = 20

CNN_THRESHOLD = 0.70
CNN_OVERRIDE = 0.95
FLOW_THRESHOLD = 2.5
GROUND_RATIO = 0.55   # relaxed ground check

# =========================
# LOAD MODEL
# =========================
def load_model():
    print("[INFO] Loading CNN-LSTM model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Model output shape:", model.output_shape)
    return model

# =========================
# OPTICAL FLOW
# =========================
def compute_optical_flow(prev_gray, gray):
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return np.mean(mag)

# =========================
# PREPROCESS
# =========================
def preprocess(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = img.astype("float32") / 255.0
    return img

# =========================
# MAIN INFERENCE
# =========================
def infer_video(video_path):
    model = load_model()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception(f"❌ Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    flow_scores = []

    prev_gray = None

    # -------------------------
    # READ VIDEO
    # -------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is None:
            flow_scores.append(0.0)
        else:
            flow_scores.append(compute_optical_flow(prev_gray, gray))

        prev_gray = gray
        frames.append(frame)

    cap.release()

    if len(frames) < SEQ_LEN:
        print("[ERROR] Video too short for inference")
        return

    fall_flags = [False] * len(frames)

    # -------------------------
    # SLIDING WINDOW INFERENCE
    # -------------------------
    for i in range(0, len(frames) - SEQ_LEN, SEQ_LEN // 2):
        clip = frames[i:i + SEQ_LEN]

        clip_arr = []
        for f in clip:
            clip_arr.append(preprocess(f))

        clip_arr = np.array(clip_arr)
        clip_arr = np.expand_dims(clip_arr, axis=0)

        pred = model.predict(clip_arr, verbose=0)
        cnn_score = float(pred[0][0])

        flow_score = np.mean(flow_scores[i:i + SEQ_LEN])

        # -------------------------
        # GROUND CHECK
        # -------------------------
        ys = []
        for f in clip:
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            y, x = np.where(gray < 240)
            if len(y) > 0:
                ys.append(np.mean(y))

        center_y = np.mean(ys) if ys else 0
        on_ground = center_y > H * GROUND_RATIO

        # -------------------------
        # FINAL DECISION LOGIC
        # -------------------------
        is_fall = False

        if cnn_score >= CNN_THRESHOLD and flow_score >= FLOW_THRESHOLD and on_ground:
            is_fall = True
        elif cnn_score >= CNN_OVERRIDE and flow_score >= FLOW_THRESHOLD:
            is_fall = True
        elif cnn_score >= 0.90 and on_ground:
            is_fall = True

        label = "FALL" if is_fall else "NO FALL"
        print(f"[{label}] CNN={cnn_score:.2f} FLOW={flow_score:.2f}")

        if is_fall:
            for k in range(i, min(i + SEQ_LEN, len(fall_flags))):
                fall_flags[k] = True

    # -------------------------
    # SAVE OUTPUT VIDEO
    # -------------------------
    out_path = os.path.splitext(video_path)[0] + "_annotated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (W, H))

    for i, frame in enumerate(frames):
        if fall_flags[i]:
            color = (0, 0, 255)
            text = "FALL"
        else:
            color = (0, 255, 0)
            text = "NO FALL"

        cv2.rectangle(frame, (10, 10), (W - 10, H - 10), color, 3)
        cv2.putText(
            frame, text, (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3
        )
        out.write(frame)

    out.release()
    print(f"[DONE] Output saved to: {out_path}")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to input video")
    args = parser.parse_args()

    infer_video(args.video)




