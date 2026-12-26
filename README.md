# ASL Gesture Recognition

End-to-end American Sign Language (ASL) image classification pipeline using TensorFlow/Keras and OpenCV.

## Setup

Install dependencies into your virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Dataset

> **Note:** The current `dataset/` folder only contains 28 test images (1 per class). You need a full training dataset (for example, the Kaggle ASL Alphabet dataset with hundreds or thousands of images per class) to train an accurate model.

If your images are in a flat folder named like `A_test.jpg` or `A_001.jpg`, organize them into class subfolders:

```powershell
.\.venv\Scripts\python.exe organize_dataset.py --source raw_images --dest dataset_train
```

Add `--dry-run` to preview changes without moving files, or `--copy` to copy instead of move.

## Train

```powershell
.\.venv\Scripts\python.exe train_model.py --data-dir dataset_train --epochs 20 --img-size 64
```

Outputs saved to `models/`:
- `models/asl_model.keras` — best checkpoint based on validation accuracy
- `models/class_names.json` — ordered class labels and model input size
- `models/training_history.json` — per-epoch training and validation metrics

## Evaluate

```powershell
.\.venv\Scripts\python.exe evaluate.py --data-dir dataset --model models/asl_model.keras --labels models/class_names.json
```

`evaluate.py` supports both class-subfolder layouts (`dataset/A/A_test.jpg`) and flat folders (`A_test.jpg`).

## Predict

Single image:

```powershell
.\.venv\Scripts\python.exe predict.py --image dataset/A/A_test.jpg
```

Real-time webcam:

```powershell
.\.venv\Scripts\python.exe predict.py --webcam
```

Webcam controls:
- `s` — append the current predicted character to the text buffer
- `b` / Backspace — delete the last character
- `c` — clear the text buffer
- `q` — quit
