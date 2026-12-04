# Fruit Dataset and Preprocessing

This folder contains the dataset loading and preprocessing work for our fruit freshness project. Model training and evaluation are handled separately by the model team.

## Dataset

Source: [Fresh and Rotten Fruits Dataset, Mendeley Data](https://data.mendeley.com/datasets/bdd69gyhv8/1).

We use **3,200 original images**, covering eight fruits: apple, banana, grape, guava, jujube, orange, pomegranate and strawberry. Each fruit has Fresh and Rotten categories: **16 classes, with 200 images per class**.

| Split | Percentage | Images per class | Total images |
| --- | --- | --- | --- |
| Train | 70% | 140 | 2,240 |
| Validation | 15% | 30 | 480 |
| Test | 15% | 30 | 480 |

Use existing `fruit_split_all8` folder so everyone uses the same image assignments. Downloading the original dataset alone does not reproduce these assignments. This repository does not create or change the split.

The author's augmented image dataset is **not used**. The pipeline applies random augmentation during training instead.

## Files

- `data_pipeline.py`: loads the three splits, builds preprocessing layers and checks every image.
- `class_names.json`: class names in label-index order (0 through 15).
- `requirements.txt`: Python dependencies.
- `.gitignore`: excludes dataset images, generated reports and model files from Git commits.
- `DATASET_ACCESS.md`: explains how the team shares the existing image split.

The image dataset is not included in this code package.

## Setup and run

The existing run used Python 3.13 and TensorFlow 2.21.0. In the terminal, open this folder and install:

```powershell
python -m pip install -r requirements.txt
```

Arrange the downloaded folders under this folder:

- `data/original/FreshApple/`, and the other 15 original class folders.
- `data/fruit_split_all8/train/FreshApple/`, and the other 15 classes.
- `data/fruit_split_all8/validation/FreshApple/`, and the other 15 classes.
- `data/fruit_split_all8/test/FreshApple/`, and the other 15 classes.

Then run:

```powershell
python data_pipeline.py
```

Alternatively, keep the images elsewhere and specify your own paths:

```powershell
python data_pipeline.py --split-root "D:\FruitData\fruit_split_all8" --original-root "D:\FruitData\Original Image"
```

`--original-root` must point directly to the folder containing `FreshApple` and the other 15 class folders. `--split-root` must contain `train`, `validation` and `test`.

The check writes a `pipeline_check_*` folder containing `pipeline_report.json`, `class_names.json` and `training_preprocessing_preview.jpg`. It processes loaded batches without saving a separate augmented image dataset. It does not train a model.

## Preprocessing

All images are loaded as RGB, resized to 224 x 224 and represented as float32.

During **training only**, preprocessing applies random horizontal flips, random rotations from -15 to +15 degrees and slight zoom-in (`height_factor=(-0.10, 0.0)`, with the aspect ratio preserved). Rotation/zoom use reflected edge filling.

Pixel scaling from [0, 255] to [-1, 1] applies during training, validation and testing. Validation and test images receive no random augmentation in normal evaluation mode.

The existing Windows pipeline run successfully processed all 3,200 images. The layout checks compare class folders, filenames and file sizes; they are not a complete duplicate or near-duplicate detection system.

## Interface for the model team

```python
from data_pipeline import load_raw_datasets, make_preprocessing

datasets, class_names, counts = load_raw_datasets(
    split_root="data/fruit_split_all8"
)
preprocessing = make_preprocessing()
```

- `datasets["train"]`, `datasets["validation"]` and `datasets["test"]` contain batches of `(images, integer_labels)`.
- At this point images are RGB, 224 x 224, float32, with pixels still in **[0, 255]**.
- Attach `preprocessing` **once** at the beginning of your Keras model, before the MobileNetV2 feature extractor. Normal Keras training/evaluation controls the random layers.
- Do **not** also divide by 255 or call MobileNetV2 `preprocess_input`; scaling is already in `make_preprocessing()`.
- Keep the same class order when displaying predictions. Label 0 corresponds to the first entry in `class_names.json`.
- RGB conversion and resizing happen in the data loader. The app must also provide RGB, 224 x 224 inputs with [0, 255] values when using a saved model that includes this preprocessing layer.

Keep the test split for final evaluation rather than choosing training settings.

## Model training

`train_model.py` trains MobileNetV2 (ImageNet weights) with a 16-class softmax head, using `load_raw_datasets()` and `make_preprocessing()` from `data_pipeline.py`.

- Stage 1: backbone frozen, head trained (Adam, lr 0.001, up to 20 epochs).
- Stage 2: last 30 backbone layers fine-tuned, BatchNorm frozen (Adam, lr 0.00001, up to 15 epochs).
- EarlyStopping (val_loss, patience 4) and ReduceLROnPlateau. The test split is not used during training.

Run locally:

```powershell
python train_model.py
```

Run on Google Colab (dataset extracted to `/content/dataset`):

```python
!python train_model.py --split-root "/content/dataset/fruit_split_all"
```

Outputs go to `training_run_<date>/`: the saved model, class names, training history, accuracy/loss curves, model summary and `training_results.json`. Training results from our run are in `results/`.

The trained model (`fruit_mobilenetv2.keras`) is shared through the team Google Drive, not GitHub. It expects RGB 224 x 224 images with pixel values 0–255, because preprocessing is inside the model. Do not apply `make_preprocessing()` again before `model.predict()`.
