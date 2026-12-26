"""Run ASL gesture predictions on a single image or live webcam feed."""

import argparse
import json
from collections import Counter, deque
from typing import List, Tuple

import cv2
import numpy as np
import tensorflow as tf


def load_metadata(labels_path: str) -> Tuple[List[str], int]:
    with open(labels_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return list(metadata["class_names"]), int(metadata["img_size"])


def preprocess_bgr(frame_bgr: np.ndarray, img_size: int) -> np.ndarray:
    """Convert BGR OpenCV image to batched float32 RGB tensor expected by the model."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size))
    return np.expand_dims(resized.astype(np.float32), axis=0)


def predict_image(args: argparse.Namespace) -> None:
    class_names, img_size = load_metadata(args.labels)
    model = tf.keras.models.load_model(args.model)

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    probs = model.predict(preprocess_bgr(img, img_size), verbose=0)[0]
    top_k = min(args.top_k, len(class_names))
    top_indices = np.argsort(probs)[::-1][:top_k]

    print(f"Top {top_k} prediction(s) for '{args.image}':")
    for rank, idx in enumerate(top_indices, start=1):
        print(f"  {rank}. {class_names[idx]} ({probs[idx] * 100:.2f}%)")


def predict_webcam(args: argparse.Namespace) -> None:
    class_names, img_size = load_metadata(args.labels)
    model = tf.keras.models.load_model(args.model)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {args.camera_index}.")

    history: deque[str] = deque(maxlen=args.smooth_window)
    sentence: List[str] = []

    print("Webcam started. Controls: 's' append, 'b' backspace, 'c' clear, 'q' quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[warning] Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            box_size = min(h, w) // 2
            x1 = (w - box_size) // 2
            y1 = (h - box_size) // 2
            x2 = x1 + box_size
            y2 = y1 + box_size

            roi = frame[y1:y2, x1:x2]
            probs = model.predict(preprocess_bgr(roi, img_size), verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            raw_label = class_names[pred_idx]

            if confidence >= args.confidence_threshold:
                history.append(raw_label)

            if history:
                smoothed_label, _ = Counter(history).most_common(1)[0]
            else:
                smoothed_label = "..."

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            status = f"{smoothed_label} ({confidence * 100:.1f}%)"
            cv2.putText(frame, status, (x1, max(30, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)

            text_display = "".join(sentence)
            cv2.rectangle(frame, (10, h - 55), (w - 10, h - 10), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"Text: {text_display}",
                (20, h - 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.imshow("ASL Gesture Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s") and smoothed_label not in ("...", "nothing"):
                sentence.append(" " if smoothed_label == "space" else smoothed_label)
            elif key in (ord("b"), 8) and sentence:
                sentence.pop()
            elif key == ord("c"):
                sentence.clear()
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict ASL gestures from an image or webcam.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", help="Path to a single image file for prediction.")
    mode.add_argument("--webcam", action="store_true", help="Run live webcam recognition.")

    parser.add_argument("--model", default="models/asl_model.keras", help="Path to saved Keras model.")
    parser.add_argument("--labels", default="models/class_names.json", help="Path to class metadata JSON.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions for --image mode.")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index for --webcam mode.")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum confidence required to update webcam prediction smoothing.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=8,
        help="Number of recent frames used for majority-vote smoothing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.webcam:
        predict_webcam(args)
    else:
        predict_image(args)
