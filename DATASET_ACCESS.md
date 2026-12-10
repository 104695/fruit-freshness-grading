# Dataset Access for Teammates

The image dataset is not included in this repository.

## 1. Original dataset

Source: [Fresh and Rotten Fruits Dataset, Mendeley Data](https://data.mendeley.com/datasets/bdd69gyhv8/1).

The original dataset contains 3,200 images across 16 classes.

**Checked original images download link:**

https://drive.google.com/file/d/1riubHpk1jaLz_Z1o5-gGtW9Yk8MHkVRY/view?usp=sharing

Extract the original images to:

```text
data/Original Image/Original Image/
```

The innermost folder must directly contain `FreshApple` and the remaining 15 class folders.

## 2. Original dataset split

**Original team split download link:**

https://drive.google.com/file/d/1uw3VtZdubiwJ7FGxGV22hfWFoq_8zFO5/view?usp=sharing

Extract the original split to:

```text
data/fruit_split_original/
```

The folder must directly contain `train`, `validation` and `test`.

This split contains 3,200 images and is retained for historical comparison. It should not be used for training or evaluating the revised model.

## 3. Revised dataset split

The revised dataset was generated after exact duplicate detection, near-duplicate review and group-aware splitting.

| Split | Images |
| --- | --- |
| Training | 2,223 |
| Validation | 474 |
| Test | 482 |
| Total | 3,179 |

**Revised team split download link:**

Pending upload to the team's shared storage.

Once available, extract the revised dataset to:

```text
data/fruit_split_cleaned/
```

Use this split for consistent training, validation and test assignments.

## 4. Reproducing the revised split

Alternatively, the cleaned split can be generated locally using the checked original images and the duplicate review records included in this repository.

Ensure that the following files are available:

- `split_dataset.py`
- `duplicate_candidates.json`
- `duplicate_decisions.json`

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

Then run:

```powershell
python split_dataset.py
```

The script generates `data/fruit_split_cleaned/` using the recorded duplicate decisions and a fixed random seed.

The original source images are not modified.

Do not independently create a new random dataset split, as this would result in inconsistent experimental assignments.

## 5. Dataset usage

The author's augmented image dataset is not used. Augmentation is performed dynamically during model training.

The original images and retained split images must have matching filenames and contents. Use the team's checked original images if they differ from the publicly available download.

Please retain the source citation above. This repository does not grant additional rights to redistribute the source images. Follow the dataset's stated licensing terms.