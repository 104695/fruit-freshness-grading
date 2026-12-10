# Fruit Freshness Classification Using MobileNetV2

This repository contains the dataset preparation, preprocessing, model training and evaluation implementation for our fruit freshness classification project using MobileNetV2.

## Dataset

Source: [Fresh and Rotten Fruits Dataset, Mendeley Data](https://data.mendeley.com/datasets/bdd69gyhv8/1).

The original dataset contains **3,200 images**, covering eight fruits: apple, banana, grape, guava, jujube, orange, pomegranate and strawberry. Each fruit has Fresh and Rotten categories, forming 16 classes.

### Dataset refinement

Inspection of the original dataset identified exact duplicates and visually similar images that could introduce data leakage between the training, validation and test sets.

The following refinements were implemented:

- Exact duplicate detection using SHA-256 hashing.
- Near-duplicate candidate detection using perceptual hashing (pHash) and pixel correlation.
- Manual review of 47 near-duplicate candidate pairs.
- Removal of seven exact duplicate images and 14 manually identified near-duplicate images.
- Group-aware dataset splitting to keep identified related images within the same split.

A total of 21 images were excluded, resulting in a revised dataset of 3,179 images. The original source images remain unchanged.

| Split | Target percentage | Original split | Revised split |
| --- | --- | --- | --- |
| Train | 70% | 2,240 | 2,223 |
| Validation | 15% | 480 | 474 |
| Test | 15% | 480 | 482 |
| Total | 100% | 3,200 | 3,179 |

The revised split was verified to contain no exact duplicate images within or across splits. Identified related image groups were also verified to remain within their assigned splits.

The author's augmented image dataset is not used. Random augmentation is applied during training instead.

## Files

- `split_dataset.py`: performs duplicate detection and generates the cleaned, group-aware dataset split.
- `review_duplicates.py`: provides an interface for manually reviewing near-duplicate candidate pairs.
- `duplicate_candidates.json`: records detected near-duplicate candidates.
- `duplicate_decisions.json`: records manual review decisions.
- `data_pipeline.py`: loads the dataset splits, builds preprocessing layers and validates image processing.
- `train_model.py`: trains and fine-tunes MobileNetV2.
- `Model_evaluation.py`: evaluates the trained model on the held-out test set.
- `camera_preprocessing.py`: handles camera acquisition and preprocessing. Model inference integration is pending.
- `class_names.json`: class names in label-index order.
- `requirements.txt`: Python dependencies.
- `DATASET_ACCESS.md`: explains dataset access and preparation.
- `.gitignore`: excludes datasets, virtual environments, caches and model files by default.

The image dataset is not included in this repository.

## Setup

The revised training run used Python 3.13 and TensorFlow 2.21.0.

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

Arrange the dataset folders as follows:

```text
data/
├── Original Image/
│   └── Original Image/
│       ├── FreshApple/
│       └── ... (remaining 15 classes)
├── fruit_split_original/
│   ├── train/
│   ├── validation/
│   └── test/
└── fruit_split_cleaned/
    ├── train/
    ├── validation/
    └── test/
```

The original split is retained for historical comparison. The cleaned split is used for the revised model.

Refer to `DATASET_ACCESS.md` for dataset access and preparation instructions.

## Dataset splitting and preprocessing validation

If the cleaned split has not already been obtained, generate it using:

```powershell
python split_dataset.py
```

The script uses the recorded duplicate review decisions and a fixed random seed to generate the cleaned split.

Validate the dataset and preprocessing pipeline:

```powershell
python data_pipeline.py --output results/revised/preprocessing
```

The preprocessing check produces:

- `pipeline_report.json`
- `class_names.json`
- `training_preprocessing_preview.jpg`

It processes loaded batches without saving a separate augmented dataset and does not train a model.

The revised preprocessing validation successfully processed all 3,179 retained images.

## Preprocessing

All images are loaded as RGB, resized to 224 × 224 and represented as float32.

During training only, preprocessing applies:

- Random horizontal flips.
- Random rotations from −15 to +15 degrees.
- Slight zoom-in using `height_factor=(-0.10, 0.0)`.

Rotation and zoom use reflected edge filling.

Pixel scaling from [0, 255] to [−1, 1] applies during training, validation and testing. Validation and test images receive no random augmentation in normal evaluation mode.

## Dataset and model interface

```python
from data_pipeline import load_raw_datasets, make_preprocessing

datasets, class_names, counts = load_raw_datasets(
    split_root="data/fruit_split_cleaned"
)

preprocessing = make_preprocessing()
```

- `datasets["train"]`, `datasets["validation"]` and `datasets["test"]` contain batches of `(images, integer_labels)`.
- Loaded images are RGB, 224 × 224, float32, with pixel values in [0, 255].
- Preprocessing is attached once at the beginning of the Keras model.
- Do not additionally divide pixel values by 255 or call MobileNetV2 `preprocess_input`.
- Use the class mapping saved alongside the trained model when interpreting predictions.

The test split is reserved for final evaluation rather than selecting training settings.

## Model training

`train_model.py` trains MobileNetV2 using ImageNet pretrained weights and a 16-class softmax classification head.

The model uses two training stages:

- Stage 1: frozen backbone with classification head training (Adam, learning rate 0.001, up to 20 epochs).
- Stage 2: fine-tuning of the last 30 backbone layers, with Batch Normalisation layers remaining frozen (Adam, learning rate 0.00001, up to 15 epochs).

EarlyStopping monitors validation loss with a patience of four epochs. ReduceLROnPlateau reduces the learning rate when validation loss stops improving.

Run locally:

```powershell
python train_model.py
```

Alternatively, run on Google Colab with the cleaned dataset extracted to the appropriate location:

```python
!python train_model.py --split-root "/content/dataset/fruit_split_cleaned" --out "/content/training_revised"
```

The default local output directory is `results/revised/training/`.

Training outputs include the saved model, class mapping, training history, accuracy and loss curves, model summary and training results.

## Model evaluation

Evaluate the revised model using:

```powershell
python Model_evaluation.py
```

The evaluation script uses the cleaned test split and loads the model and class mapping from `results/revised/training/`.

Evaluation outputs are saved in `results/revised/evaluation/`:

- `classification_report_test.txt`
- `confusion_matrix_test.png`
- `test_results.json`

The evaluation includes overall classification accuracy, per-class precision, recall and F1-score, fresh-versus-rotten classification metrics, confusion matrices and misclassification analysis.

### Experimental results

| Metric | Original model | Revised model |
| --- | --- | --- |
| Test images | 480 | 482 |
| Correct predictions | 473 | 471 |
| Test accuracy (16 classes) | 98.54% | 97.72% |

The revised model additionally achieved:

- Validation accuracy: 98.10%.
- Test macro F1-score: 97.7%.
- Fresh-versus-rotten test accuracy: 98.34%.
- Rotten fruit recall: 96.68%.

The revised dataset splitting procedure addresses identified duplicate leakage. However, the original and revised test sets contain different image assignments, so the performance difference cannot be attributed solely to duplicate removal.

## Saved models

- Original model: `models/fruit_mobilenetv2_original.keras`
- Revised model: `results/revised/training/fruit_mobilenetv2.keras`

The revised model is intended for subsequent camera integration.

Both models expect RGB images resized to 224 × 224 with pixel values in [0, 255]. Preprocessing is embedded within the models and must not be applied again before prediction.

## Output protection

The revised preprocessing, training and evaluation scripts use separate output directories to preserve experimental results.

Existing output directories must not be overwritten. When repeating an experiment, archive the existing outputs or specify a new output directory where supported.

Original experimental reports are retained in `results/original/`, while revised experimental reports are stored in `results/revised/`.

## Limitations

Duplicate detection uses hashing, image similarity and manual review. Although the identified duplicate and related-image relationships have been addressed, undetected near-duplicates may remain.

The model has been evaluated on the held-out dataset. Performance on real-world camera input remains to be evaluated.