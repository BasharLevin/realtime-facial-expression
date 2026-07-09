# Real-Time Facial Expression Classifier

CNN pipeline for classifying visible facial expressions from face images. The labels are:
`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, and `neutral`.

This project classifies visible facial-expression categories in images. It must not be used to claim knowledge of a person's true emotions, intent, personality, or mental state.

## UI Preview

![Real-Time Facial Emotion Recognition dashboard preview](face_class.png)

## Architecture

```text
FER2013 / folder dataset
        |
        v
prepare_fer2013.py -> data/fer2013_prepared/{train,valid,test}/<label>/*.png
        |
        v
FacialExpressionDataset + torchvision transforms
        |
        v
LightweightExpressionCNN
        |
        v
checkpoints/best.pt
        |
        v
evaluate.py -> metrics JSON + confusion matrix plot + per-class F1 plot
        |
        v
run_webcam.py -> OpenCV Haar face crop -> MobileNetV3 visible-expression inference
```

## Kaggle FER2013 Setup

Do not commit Kaggle credentials. The Kaggle API reads credentials from your local machine or Colab runtime.

1. Create a Kaggle API token from your Kaggle account settings.
2. Store it outside the repository:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

3. Install the Kaggle CLI:

```bash
python -m pip install kaggle
```

4. Download FER2013 after accepting the dataset terms on Kaggle:

```bash
mkdir -p data/kaggle
kaggle datasets download -d msambare/fer2013 -p data/kaggle --unzip
```

Many Kaggle FER2013 exports contain `train/<label>` and `test/<label>` folders. Prepare them:

```bash
python scripts/prepare_fer2013.py \
  --input data/kaggle/train \
  --output data/fer2013_prepared \
  --split train

python scripts/prepare_fer2013.py \
  --input data/kaggle/test \
  --output data/fer2013_prepared \
  --split test
```

If your FER2013 download is a CSV with `emotion` and `pixels` columns:

```bash
python scripts/prepare_fer2013.py \
  --input data/kaggle/fer2013.csv \
  --output data/fer2013_prepared \
  --split auto \
  --format csv
```

For CSV files, `--split auto` uses FER2013 `Usage` values: `Training` becomes `train`, `PublicTest` becomes `valid`, and `PrivateTest` becomes `test`.

## Local Mac Setup

Use Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run checks:

```bash
python -m ruff check .
python -m pytest
```

## Train Locally

```bash
python scripts/train.py \
  --config configs/lightweight_cnn.yaml \
  --dataset-root data/fer2013_prepared/train \
  --device auto
```

The best checkpoint is saved to `checkpoints/best.pt` for the default config.

## MobileNetV3-Small Transfer Learning

The baseline CNN remains the lightweight real-time model:

- model: `lightweight_cnn`
- input: grayscale `48x48`
- default Colab config: `configs/colab_gpu.yaml`

The transfer-learning model is MobileNetV3-Small:

- model: `mobilenetv3_small`
- pretrained weights: ImageNet weights from `torchvision`
- input: RGB `224x224`
- checkpoint metric: validation macro F1
- training plan: freeze the backbone for 5 epochs, then fine-tune the last feature blocks
- default Colab config: `configs/mobilenetv3_colab.yaml`

Train MobileNetV3-Small in Colab:

```bash
python scripts/train.py \
  --config configs/mobilenetv3_colab.yaml \
  --dataset-root data/fer2013_prepared/train \
  --device cuda
```

Evaluate MobileNetV3-Small:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/colab_mobilenetv3_small/best.pt \
  --dataset-root data/fer2013_prepared/test \
  --output-dir outputs/mobilenetv3_evaluation \
  --device cuda
```

## Evaluate

Evaluate a trained checkpoint on a prepared test folder:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/best.pt \
  --dataset-root data/fer2013_prepared/test \
  --output-dir outputs/evaluation \
  --device auto
```

Outputs include:

- `outputs/evaluation/evaluation_metrics.json`
- `outputs/evaluation/evaluation_confusion_matrix.png`
- `outputs/evaluation/evaluation_per_class_f1.png`

Training outputs include:

- `training_metrics.json`
- `training_loss.png`
- `validation_accuracy.png`
- `validation_macro_f1.png`

## Compare Baseline And MobileNetV3

After evaluating both models, generate a compact comparison table:

```bash
python scripts/compare_results.py \
  --baseline outputs/baseline_evaluation/evaluation_metrics.json \
  --mobilenet outputs/mobilenetv3_evaluation/evaluation_metrics.json
```

Suggested evaluation flow:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/colab_lightweight_cnn/best.pt \
  --dataset-root data/fer2013_prepared/test \
  --output-dir outputs/baseline_evaluation \
  --device cuda

python scripts/evaluate.py \
  --checkpoint checkpoints/colab_mobilenetv3_small/best.pt \
  --dataset-root data/fer2013_prepared/test \
  --output-dir outputs/mobilenetv3_evaluation \
  --device cuda
```

## Google Colab Training

1. Open `notebooks/colab_training.ipynb` in Colab.
2. Enable GPU: `Runtime > Change runtime type > GPU`.
3. Upload your Kaggle token to the Colab runtime or mount Google Drive. Do not commit `kaggle.json`.
4. Install dependencies:

```bash
pip install -r requirements.txt
pip install kaggle
```

5. Download and prepare FER2013:

```bash
mkdir -p ~/.kaggle data/kaggle
cp /content/drive/MyDrive/kaggle/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
kaggle datasets download -d msambare/fer2013 -p data/kaggle --unzip
python scripts/prepare_fer2013.py --input data/kaggle/train --output data/fer2013_prepared --split train
python scripts/prepare_fer2013.py --input data/kaggle/test --output data/fer2013_prepared --split test
```

6. Train with Colab defaults:

```bash
python scripts/train.py \
  --config configs/colab_gpu.yaml \
  --dataset-root data/fer2013_prepared/train \
  --device cuda
```

7. Evaluate:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/colab_lightweight_cnn/best.pt \
  --dataset-root data/fer2013_prepared/test \
  --output-dir outputs/colab_evaluation \
  --device cuda
```

## Download The Trained Model To Your Mac

In Colab, copy the checkpoint to Google Drive:

```bash
mkdir -p /content/drive/MyDrive/facial_expression_checkpoints
cp checkpoints/colab_lightweight_cnn/best.pt \
  /content/drive/MyDrive/facial_expression_checkpoints/best.pt
```

On your Mac, download `best.pt` from Google Drive and place it in this repository:

```bash
mkdir -p checkpoints
mv ~/Downloads/best.pt checkpoints/best.pt
```

Then verify it locally:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/best.pt \
  --dataset-root data/fer2013_prepared/test \
  --output-dir outputs/evaluation \
  --device auto
```

## Real-Time Webcam Demo On Mac

The webcam demo requires a trained MobileNetV3-Small checkpoint. The default path is:

```text
checkpoints/best.pt
```

If your Colab checkpoint is saved as `checkpoints/colab_mobilenetv3_small/best.pt`, copy or move it:

```bash
mkdir -p checkpoints
cp checkpoints/colab_mobilenetv3_small/best.pt checkpoints/best.pt
```

On macOS, allow camera access for the terminal app you use:

```text
System Settings > Privacy & Security > Camera
```

Run:

```bash
python scripts/run_webcam.py --checkpoint checkpoints/best.pt
```

The app:

- uses webcam source `0` by default
- detects the largest visible face with OpenCV Haar cascade face detection
- adds padding around the face crop
- runs MobileNetV3 with RGB `224x224` ImageNet preprocessing
- displays the predicted visible expression, confidence, FPS, and face box
- smooths probabilities over the last 10 frames
- exits when you press `q`

Use a different camera source if needed:

```bash
python scripts/run_webcam.py --checkpoint checkpoints/best.pt --source 1
```
