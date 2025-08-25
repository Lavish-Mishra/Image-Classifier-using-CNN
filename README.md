# Cats vs Dogs — Image Classifier using CNN (TensorFlow/Keras)

A compact end‑to‑end image classification project that trains a Convolutional Neural Network (CNN) to distinguish **cats** and **dogs**. The script handles dataset download/unzip, data pipeline (including augmentation), model training, learning‑curve plots, predictions, and a simple final accuracy estimate on a small test set.

## Features

- **Auto‑download dataset** from freeCodeCamp and unzip locally.
- **Directory‑based data loaders** for train/validation/test with `ImageDataGenerator`.
- **On‑the‑fly data augmentation** (flip, zoom, shear, brightness, rotation; optional ZCA whitening).
- **CNN architecture** with three Conv2D+MaxPool blocks and dense head.
- **Training curves** (accuracy/loss) rendered via Matplotlib.
- **Quick evaluation** on a tiny test set + hardcoded key to show % identified.

## Project Layout

```
Image Classifier using CNN.py   # Single runnable script (TensorFlow 2.x + Keras)
cats_and_dogs/                 # Created after running the script
├─ train/
├─ validation/
└─ test/ (script moves images into test/dummy to satisfy directory loader)
```
> You don’t need to download data manually—the script does it for you.

## Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Matplotlib

Install (CPU-only example):
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install "tensorflow>=2.11" numpy matplotlib
```

> **GPU (optional):** Install the GPU build of TensorFlow compatible with your CUDA/cuDNN stack.

## How to Run

```bash
python "Image Classifier using CNN.py"
```
What it does, step by step:
1. Downloads and unzips **cats_and_dogs.zip** into `./cats_and_dogs`.
2. Builds train/validation/test generators with rescaling to `[0,1]` and, later, augmentation.
3. Constructs and compiles the CNN (`adam`, `binary_crossentropy`, `accuracy`).
4. Trains for **15 epochs** with **steps_per_epoch=10** and **validation_steps=10**.
5. Plots Accuracy/Loss curves.
6. Generates predictions for the test set, converts probabilities to class labels, and prints an overall percentage.

## Key Settings (you can tweak these)

- **Image size:** 150×150 RGB
- **Batch size:** 128
- **Epochs:** 15 (adjust up for better accuracy)
- **Augmentation:** `horizontal_flip`, `zoom_range=0.4`, `shear_range=0.4`, `brightness_range=(0.2, 1.5)`, `rotation_range=30`, `zca_whitening=True`
- **Model:**
  - `Conv2D(32, 3×3)` → `MaxPool(2×2)`
  - `Conv2D(64, 3×3)` → `MaxPool(2×2)`
  - `Conv2D(128, 3×3)` → `MaxPool(2×2)`
  - `Flatten` → `Dense(128, relu)` → `Dense(1, sigmoid)`

## Notes & Tips

- **Directory loaders:** The script moves test images into `test/dummy/` so `flow_from_directory` sees a subfolder; don’t rename it unless you also change the code.
- **ZCA whitening:** If you keep `zca_whitening=True`, Keras expects the generator to be “fit” on data to estimate whitening matrices. If you hit warnings or slowdowns, either call `train_image_generator.fit(sample_batch)` or set `zca_whitening=False`.
- **Class mapping:** `train_data_gen.class_indices` prints label→index mapping so you know whether `1` is dog or cat on your run.
- **Performance:** Increase `steps_per_epoch`, `validation_steps`, and/or number of epochs for stronger training. Consider adding dropout or L2 if you observe overfitting.
- **Reproducibility:** For consistent runs, set `tf.random.set_seed(…)` before model building.

## Example Output (abridged)

```
Found 2000 images belonging to 2 classes.
Found 1000 images belonging to 2 classes.
...
Epoch 15/15
...
Training and Validation Accuracy/Loss plots shown.
Your model correctly identified 82.00% of the images of cats and dogs.
```

> Numbers above are illustrative; actual scores depend on hardware and random seeds.

## Extending

- Swap the head for **GlobalAveragePooling2D** and try a **pretrained backbone** (e.g., MobileNetV2) for a big accuracy jump.
- Add **Dropout** between dense layers to regularize.
- Save and load models with `model.save('model.keras')` and `tf.keras.models.load_model(...)`.
