"""Evaluate a trained ASL gesture recognition model on labeled test images."""

import argparse
import json
import os
from typing import List, Tuple

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def load_metadata(labels_path: str) -> Tuple[List[str], int]:
    with open(labels_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return list(metadata["class_names"]), int(metadata["img_size"])


def collect_labeled_images(data_dir: str, class_names: List[str]) -> List[Tuple[str, str]]:
    """Collect (image_path, true_label) pairs from subfolder or flat directory layouts."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Evaluation directory not found: {data_dir}")

    valid_labels = set(class_names)
    items: List[Tuple[str, str]] = []

    subdirs = [
        entry
        for entry in sorted(os.scandir(data_dir), key=lambda e: e.name)
        if entry.is_dir() and not entry.name.startswith(".")
    ]
    if subdirs:
        for subdir in subdirs:
            if subdir.name not in valid_labels:
                print(f"[skip] Unknown class folder: {subdir.name}")
                continue
            for file_entry in sorted(os.scandir(subdir.path), key=lambda e: e.name):
                if file_entry.is_file() and file_entry.name.lower().endswith(IMAGE_EXTENSIONS):
                    items.append((file_entry.path, subdir.name))
    else:
        for file_entry in sorted(os.scandir(data_dir), key=lambda e: e.name):
            if not (file_entry.is_file() and file_entry.name.lower().endswith(IMAGE_EXTENSIONS)):
                continue
            label = os.path.splitext(file_entry.name)[0].split("_", 1)[0].strip()
            if label not in valid_labels:
                print(f"[skip] Unknown label '{label}' for file: {file_entry.name}")
                continue
            items.append((file_entry.path, label))

    return items


def load_image_rgb(path: str, img_size: int) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    return img.astype(np.float32)


def evaluate(args: argparse.Namespace) -> None:
    class_names, img_size = load_metadata(args.labels)
    label_to_idx = {name: i for i, name in enumerate(class_names)}

    items = collect_labeled_images(args.data_dir, class_names)
    if not items:
        raise ValueError(f"No matching labeled images found in '{args.data_dir}'.")

    images = []
    y_true = []
    paths = []
    for path, label in items:
        try:
            images.append(load_image_rgb(path, img_size))
            y_true.append(label_to_idx[label])
            paths.append(path)
        except Exception as exc:
            print(f"[warning] Skipping {path}: {exc}")

    if not images:
        raise ValueError("No valid images could be loaded for evaluation.")

    model = tf.keras.models.load_model(args.model)
    x_eval = np.stack(images, axis=0)
    probs = model.predict(x_eval, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    print(f"Evaluated {len(y_true)} image(s). Accuracy: {acc * 100:.2f}%")

    present_labels = sorted(set(y_true) | set(y_pred.tolist()))
    present_names = [class_names[i] for i in present_labels]
    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=present_labels,
            target_names=present_names,
            zero_division=0,
        )
    )

    misclassified = [
        (paths[i], class_names[y_true[i]], class_names[y_pred[i]], float(probs[i, y_pred[i]]))
        for i in range(len(y_true))
        if y_true[i] != y_pred[i]
    ]
    if misclassified:
        print(f"Misclassified ({len(misclassified)}):")
        for path, actual, predicted, conf in misclassified:
            print(f"  {path}: true={actual}, pred={predicted} ({conf * 100:.1f}%)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained ASL model.")
    parser.add_argument("--data-dir", default="dataset", help="Path to labeled test images.")
    parser.add_argument("--model", default="models/asl_model.keras", help="Path to saved Keras model.")
    parser.add_argument("--labels", default="models/class_names.json", help="Path to class metadata JSON.")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
