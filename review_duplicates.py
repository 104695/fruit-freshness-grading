from pathlib import Path
import json
import cv2
import numpy as np

project_path = Path(__file__).resolve().parent
dataset_path = project_path / "data" / "Original Image" / "Original Image"

candidates_path = project_path / "duplicate_candidates.json"
decisions_path = project_path / "duplicate_decisions.json"

# Load candidate pairs
with open(candidates_path, "r") as file:
    candidates = json.load(file)

# Load previous decisions if available
if decisions_path.exists():
    with open(decisions_path, "r") as file:
        decisions = json.load(file)
else:
    decisions = []

key_actions = {
    ord("d"): "duplicate",
    ord("g"): "group",
    ord("k"): "keep"
}

for index, pair in enumerate(candidates):

    # Skip previously reviewed pairs
    if any(
        decision["image1"] == pair["image1"]
        and decision["image2"] == pair["image2"]
        for decision in decisions
    ):
        continue

    image1 = cv2.imread(str(dataset_path / pair["image1"]))
    image2 = cv2.imread(str(dataset_path / pair["image2"]))

    if image1 is None or image2 is None:
        raise ValueError("Cannot read candidate images")

    image1 = cv2.resize(image1, (400, 400))
    image2 = cv2.resize(image2, (400, 400))

    comparison = np.hstack((image1, image2))

    print(f"\nPair {index + 1}/{len(candidates)}")
    print("Left:", pair["image1"])
    print("Right:", pair["image2"])
    print("pHash similarity:", pair["phash_similarity"])
    print("Pixel correlation:", pair["pixel_correlation"])
    print("D = Duplicate | G = Group | K = Keep | Q = Quit")

    cv2.imshow("Duplicate Review", comparison)

    while True:
        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Review paused. Decisions saved.")

        if key in key_actions:
            pair["decision"] = key_actions[key]
            decisions.append(pair)

            with open(decisions_path, "w") as file:
                json.dump(decisions, file, indent=4)

            break

cv2.destroyAllWindows()
print("\nReview completed.")