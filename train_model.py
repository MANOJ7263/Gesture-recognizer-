"""Train a CNN classifier for ASL hand gestures using TensorFlow/Keras."""

import argparse
import json
import os
from typing import Dict, List, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def inspect_dataset(data_dir: str) -> Tuple[List[str], Dict[str, int]]:
    """Return sorted class folders and image counts per class."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_names = sorted(
        entry.name
        for entry in os.scandir(data_dir)
        if entry.is_dir() and not entry.name.startswith(".")
    )
    if not class_names:
        raise ValueError(f"No class subdirectories found in '{data_dir}'.")

    counts: Dict[str, int] = {}
    for cls in class_names:
        cls_path = os.path.join(data_dir, cls)
        counts[cls] = sum(
            1
            for entry in os.scandir(cls_path)
            if entry.is_file() and entry.name.lower().endswith(IMAGE_EXTENSIONS)
        )
    return class_names, counts


def build_model(img_size: int, num_classes: int, learning_rate: float) -> tf.keras.Model:
    """Build a regularized 3-block CNN with built-in augmentation and rescaling."""
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomRotation(0.08),
            layers.RandomTranslation(0.08, 0.08),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    model = models.Sequential(
        [
            layers.Input(shape=(img_size, img_size, 3)),
            data_augmentation,
            layers.Rescaling(1.0 / 255.0),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_datasets(
    data_dir: str,
    img_size: int,
    batch_size: int,
    val_split: float,
    seed: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    """Create training and validation tf.data pipelines in RGB order."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="int",
    )

    class_names = list(train_ds.class_names)
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(buffer_size=1000, seed=seed).prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)
    return train_ds, val_ds, class_names


def train(args: argparse.Namespace) -> None:
    class_dirs, counts = inspect_dataset(args.data_dir)
    total_images = sum(counts.values())
    min_per_class = min(counts.values())

    print(f"Found {total_images} image(s) across {len(class_dirs)} class(es).")
    if total_images == 0:
        raise ValueError(f"No images found inside class folders of '{args.data_dir}'.")

    if min_per_class < 10:
        print(
            f"[WARNING] Minimum images in a class is {min_per_class}. "
            "A CNN needs many more images per class (ideally 200+) for reliable generalization."
        )

    os.makedirs(args.output_dir, exist_ok=True)

    train_ds, val_ds, class_names = load_datasets(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        val_split=args.val_split,
        seed=args.seed,
    )

    model = build_model(
        img_size=args.img_size,
        num_classes=len(class_names),
        learning_rate=args.learning_rate,
    )
    model.summary()

    model_path = os.path.join(args.output_dir, "asl_model.keras")
    labels_path = os.path.join(args.output_dir, "class_names.json")
    history_path = os.path.join(args.output_dir, "training_history.json")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # Ensure a model artifact exists even if validation split produced empty batches
    if not os.path.exists(model_path):
        model.save(model_path)

    metadata = {
        "class_names": class_names,
        "img_size": args.img_size,
        "num_classes": len(class_names),
    }
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    serializable_history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(serializable_history, f, indent=2)

    print(f"Saved model to {model_path}")
    print(f"Saved class metadata to {labels_path}")
    print(f"Saved training history to {history_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an ASL gesture recognition CNN.")
    parser.add_argument("--data-dir", default="dataset", help="Path to class-organized dataset.")
    parser.add_argument("--output-dir", default="models", help="Directory to save model artifacts.")
    parser.add_argument("--img-size", type=int, default=64, help="Square image resize dimension.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum training epochs.")
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for validation.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset split/shuffle.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
