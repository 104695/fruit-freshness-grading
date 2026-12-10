import json
from pathlib import Path
import random
import shutil
import hashlib #to detect duplicate images using SHA-256 hash
import cv2 #image reading, rezizing, and DCT calculation
import numpy as np 
from itertools import combinations 

project_path = Path(__file__).resolve().parent
dataset_path = project_path/"data"/"Original Image"/"Original Image"
output_path = project_path/"data"/"fruit_split_cleaned"

fruits = [
    "Apple",
    "Banana",
    "Grape",
    "Guava",
    "Jujube",
    "Orange",
    "Pomegranate",
    "Strawberry"
]

class_names = [
    f"{condition}{fruit}"
    for condition in ["Fresh", "Rotten"]
    for fruit in fruits
]

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

#to detect duplicate images using SHA-256 hash
def calculate_sha256(file_path):
    with open(file_path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()

def calculate_phash(file_path):
    image = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read image: {file_path}")

    image = cv2.resize(image, (32, 32))
    image = np.float32(image)

    dct = cv2.dct(image)
    low_freq = dct[:8, :8]

    median = np.median(low_freq)

    return (low_freq > median).flatten()

def calculate_similarity(hash1, hash2):
    distance = np.count_nonzero(hash1 != hash2)
    similarity = (1 - distance / len(hash1)) * 100

    return distance, similarity

def calculate_pixel_correlation(path1, path2):
    image1 = cv2.imread(str(path1))
    image2 = cv2.imread(str(path2))

    if image1 is None or image2 is None:
        raise ValueError("Cannot read images")

    image1 = cv2.resize(image1, (224, 224))
    image2 = cv2.resize(image2, (224, 224))

    correlation = np.corrcoef(
        image1.flatten(),
        image2.flatten()
    )[0, 1]

    return correlation

# 先检查全部类别，确认有图片才开始复制
class_files = {}

for class_name in class_names:
    folder = dataset_path / class_name

    if not folder.is_dir():
        raise SystemExit(f"Class folder not found: {folder}")

    files = sorted(
        file for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in image_extensions
    )

    if not files:
        raise SystemExit(f"No images found: {class_name}")

    class_files[class_name] = files

#detect exact duplicate images
hash_groups = {}

for class_name, files in class_files.items():
    for file in files:
        file_hash = calculate_sha256(file)

        if file_hash not in hash_groups:
            hash_groups[file_hash] = []

        hash_groups[file_hash].append(file)

exact_duplicates = [
    files for files in hash_groups.values()
    if len(files) > 1
]

print("\nExact duplicate groups:", len(exact_duplicates))

for group in exact_duplicates:
    print("\nDuplicate group:")

    for file in group:
        print(file.relative_to(dataset_path))

# Calculate perceptual hashes
phash_values = {}

for files in class_files.values():
    for file in files:
        phash_values[file] = calculate_phash(file)

print("\nImages hashed:", len(phash_values))

# Detect potential near-duplicates
near_duplicates = []

for class_name, files in class_files.items():
    for file1, file2 in combinations(files, 2):

        distance, similarity = calculate_similarity(
            phash_values[file1],
            phash_values[file2]
        )

        if distance <= 4:

            # Skip already identified exact duplicates
            if calculate_sha256(file1) == calculate_sha256(file2):
                continue

            correlation = calculate_pixel_correlation(
                file1, file2
            )

            near_duplicates.append(
                (file1, file2, distance, similarity, correlation)
            )

# Rank candidates by pixel correlation
near_duplicates.sort(
    key=lambda pair: pair[4],
    reverse=True
)

print("\nPotential near-duplicate pairs:", len(near_duplicates))

for file1, file2, distance, similarity, correlation in near_duplicates:

    print(f"\n{file1.relative_to(dataset_path)}")
    print(f"{file2.relative_to(dataset_path)}")
    print(f"Hamming distance: {distance}")
    print(f"pHash similarity: {similarity:.2f}%")
    print(f"Pixel correlation: {correlation:.5f}")

# Save potential near-duplicate candidates
candidates = []

for file1, file2, distance, similarity, correlation in near_duplicates:
    candidates.append({
        "image1": file1.relative_to(dataset_path).as_posix(),
        "image2": file2.relative_to(dataset_path).as_posix(),
        "hamming_distance": int(distance),
        "phash_similarity": float(similarity),
        "pixel_correlation": float(correlation)
    })

with open(project_path / "duplicate_candidates.json", "w") as file:
    json.dump(candidates, file, indent=4)

print("\nDuplicate candidates saved.")

# Load manually reviewed decisions
with open(project_path / "duplicate_decisions.json", "r") as file:
    decisions = json.load(file)

candidate_pairs = {
    (pair["image1"], pair["image2"])
    for pair in candidates
}

reviewed_pairs = {
    (pair["image1"], pair["image2"])
    for pair in decisions
}

if candidate_pairs != reviewed_pairs:
    raise SystemExit("Candidate pairs and reviewed decisions do not match.")

# Track related images
parents = {
    file: file
    for files in class_files.values()
    for file in files
}

def find(file):
    if parents[file] != file:
        parents[file] = find(parents[file])

    return parents[file]

def union(file1, file2):
    root1 = find(file1)
    root2 = find(file2)

    if root1 != root2:
        parents[root2] = root1

# Merge exact duplicate groups
for group in exact_duplicates:
    for file in group[1:]:
        union(group[0], file)

# Merge manually confirmed near-duplicates
for pair in decisions:
    if pair["decision"] == "duplicate":
        file1 = dataset_path / pair["image1"]
        file2 = dataset_path / pair["image2"]

        union(file1, file2)

# Retain one representative per duplicate group
representatives = {
    file: find(file)
    for file in parents
}

removed_files = {
    file for file, representative in representatives.items()
    if file != representative
}

for class_name in class_files:
    class_files[class_name] = [
        file for file in class_files[class_name]
        if file not in removed_files
    ]

print("\nDuplicate images excluded:", len(removed_files))
print("Remaining images:", sum(
    len(files) for files in class_files.values()
))

# Group related photographs using retained representatives
for pair in decisions:
    if pair["decision"] == "group":
        file1 = representatives[dataset_path / pair["image1"]]
        file2 = representatives[dataset_path / pair["image2"]]

        union(file1, file2)

# 避免混入之前运行留下的文件
if output_path.exists():
    raise SystemExit(
        f"Output folder already exists: {output_path}\n"
        "Please check the existing results before running again."
    )

# 固定种子，让同一批数据的划分可以重现
rng = random.Random(42)

totals = {
    "train": 0,
    "validation": 0,
    "test": 0
}

for class_name, files in class_files.items():

    # Collect related images into groups
    image_groups = {}

    for file in files:
        group_id = find(file)

        if group_id not in image_groups:
            image_groups[group_id] = []

        image_groups[group_id].append(file)

    groups = list(image_groups.values())
    rng.shuffle(groups)

    # Target number of images per split
    targets = {
        "train": int(len(files) * 0.70),
        "validation": int(len(files) * 0.15)
    }

    targets["test"] = (
        len(files)
        - targets["train"]
        - targets["validation"]
    )

    splits = {
        "train": [],
        "validation": [],
        "test": []
    }

    # Assign entire groups to the same split
    for group in groups:

        split_name = max(
            splits,
            key=lambda name: targets[name] - len(splits[name])
        )

        splits[split_name].extend(group)

    for split_name, selected_files in splits.items():
        destination_folder = output_path / split_name / class_name
        destination_folder.mkdir(parents=True, exist_ok=True)

        for source in selected_files:
            relative_path = source.relative_to(
                dataset_path / class_name
            )

            destination = destination_folder / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(source, destination)

        totals[split_name] += len(selected_files)

    print(
        f"{class_name}: "
        f"train={len(splits['train'])}, "
        f"validation={len(splits['validation'])}, "
        f"test={len(splits['test'])}"
    )

print("\nTotals:", totals)
print("Dataset saved to:", output_path)