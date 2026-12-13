# Fruit Freshness Classification Using MobileNetV2

This repository contains the dataset preparation, preprocessing, model training, evaluation and camera-based inference implementation for our fruit freshness classification project using MobileNetV2. The application supports both manual image capture and real-time frame-based classification.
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
- `camera_integration.py`: implements camera acquisition, region of interest (ROI) extraction, preprocessing, manual and real-time classification, prediction display and result saving.
- `class_names.json`: class names in label-index order.
- `requirements.txt`: Python dependencies.
- `DATASET_ACCESS.md`: explains dataset access and preparation.
- `.gitignore`: excludes datasets, virtual environments, caches, camera testing captures and model files by default.
The image dataset is not included in this repository.

## Setup

The revised training run used Python 3.13 and TensorFlow 2.21.0.

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

If reproducing dataset preparation, model training or held-out evaluation, arrange the dataset folders as follows. 
Dataset downloads are not required for camera-based classification or reviewing existing experimental results.

```text
data/
├── Original Image/
│   └── Original Image/
│       ├── FreshApple/
│       └── ... (remaining 15 classes)
├── fruit_split_all/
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

### Quick start

The revised model has already been trained and evaluated. Existing experimental results are available in `results/revised/`.

For camera-based classification and practical camera testing, teammates only need to install the required dependencies and run `camera_integration.py`. There is no need to download the image datasets or rerun dataset splitting, preprocessing validation, model training or held-out evaluation.

The remaining instructions are provided for experimental reproducibility.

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

The revised model is used by the camera-based classification application.

Both models expect RGB images resized to 224 × 224 with pixel values in [0, 255]. Preprocessing is embedded within the models and must not be applied again before prediction.

## Camera integration

The camera application uses OpenCV for image acquisition and display, and the revised MobileNetV2 model for fruit freshness classification.

The application supports laptop webcams and compatible mobile phone cameras recognised by the operating system as camera devices.

### Running the application

Run:

```powershell
python camera_integration.py
```

Enter the camera index when prompted. Index `0` typically corresponds to the default webcam, while additional camera devices may use indices `1`, `2` or higher.

For mobile phone camera input, configure the phone as a connected camera through a supported operating system feature, such as Windows Phone Link, before running the application.

The revised trained model and its corresponding class mapping must be available in `results/revised/training/`. The image dataset is not required for camera inference.

### Camera processing pipeline

1. Acquire a camera frame using OpenCV.
2. Extract a centred square region of interest (ROI), covering 80% of the shorter frame dimension.
3. Convert the extracted image from BGR to RGB.
4. Convert pixel values to float32 and resize the image to 224 × 224 using bilinear interpolation.
5. Add a batch dimension to produce an input shape of (1, 224, 224, 3).
6. Perform inference using the revised MobileNetV2 model.
7. Display the predicted fruit type, freshness condition, confidence and inference latency.

Pixel normalisation is performed by the preprocessing layers embedded within the trained model. No additional external normalisation is applied.

### Operating modes

The application provides two classification modes:

- **Manual mode:** classification is performed when the user presses the capture key.
- **Real-time mode:** camera frames are automatically classified at a configured minimum interval of 0.5 seconds between classification attempts.

Manual mode is enabled by default. The actual prediction frequency in real-time mode depends on camera acquisition and model inference performance.

The unified interface displays the live camera feed and the latest classification result side by side. The result panel retains the classified ROI and its corresponding prediction information until a new classification is performed.

### Keyboard controls

| Key | Function |
| --- | --- |
| C | Capture and classify the current ROI |
| R | Toggle between manual and real-time classification |
| S | Save the latest classification result |
| Q | Quit the application |

Position the fruit inside the green square and ensure the application window is focused before using the keyboard controls.

### Prediction display

The classification panel displays:

- The latest classified ROI.
- Predicted fruit type.
- Predicted freshness condition, displayed in green for Fresh and red for Rotten.
- Prediction confidence, expressed as a percentage.
- Inference latency, measured in milliseconds.

Inference latency measures the duration of the model prediction call, rather than the complete camera processing pipeline.

### Saving classification results

Press S to save the latest classified ROI and its corresponding prediction panel.

The application automatically creates the following output directory:

```text
results/revised/camera_testing/
```

Each saved result consists of two JPEG files:

```text
YYYYMMDD_HHMMSS_ffffff_PredictedClass_roi.jpg
YYYYMMDD_HHMMSS_ffffff_PredictedClass_result.jpg
```

The ROI image contains the classified region without annotations, while the result image contains the classified region and prediction information.

Timestamped filenames reduce the risk of overwriting previous captures. Saving is available in both manual and real-time modes.

Camera testing captures are excluded from version control by default.

## Output protection

The revised preprocessing, training and evaluation scripts use separate output directories to preserve experimental results.

Existing output directories must not be overwritten. When repeating an experiment, archive the existing outputs or specify a new output directory where supported.

Original experimental reports are retained in `results/original/`, while revised experimental reports are stored in `results/revised/`.

## Revisiting the original implementation

The current implementation uses `data/fruit_split_cleaned/` by default. The original dataset split is retained in `data/fruit_split_all/` for historical comparison.

The original trained model is available at `models/fruit_mobilenetv2_original.keras`, while its historical experimental results are retained in `results/original/`.

Teammates can review these existing results without rerunning dataset preparation, model training or evaluation.

If further experiments using the original dataset split are required, specify the appropriate dataset, model, class mapping and output paths. Use separate output directories to avoid overwriting the existing experimental results.

Note that running the current implementation using the original dataset split does not necessarily reproduce the exact historical experiment, as the implementation and execution environment may differ.

The `split_dataset.py` script is specifically intended to generate the revised, cleaned dataset split and should not be used to recreate the original random split.

## Limitations

Duplicate detection uses hashing, image similarity and manual review. Although the identified duplicate and related-image relationships have been addressed, undetected near-duplicates may remain.

The model has been quantitatively evaluated on the held-out dataset, and the camera application has undergone preliminary functional testing. Further practical evaluation is required to assess classification performance under real-world conditions.

Camera-based classification may be affected by lighting conditions, camera quality, background complexity, viewing angle, fruit positioning and differences between camera input and the training dataset.

The model is limited to the 16 predefined classes and does not explicitly detect unsupported fruits, non-fruit objects or empty frames. Prediction confidence represents the model's softmax output and does not guarantee prediction correctness.

Real-time classification operates on individual camera frames rather than temporal video information. Inference is performed synchronously, which may temporarily reduce camera preview responsiveness.

The application classifies visual freshness characteristics and is not intended to determine whether a fruit is safe for consumption.