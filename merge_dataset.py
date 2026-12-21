import os
import shutil
import random
from pathlib import Path
from collections import Counter

# ============================================================
# ROADGUARDIAN AI - DATASET MERGING SCRIPT
# ============================================================

# ------------------------------------------------------------
# 1. PROJECT PATH
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

RAD_DIR = PROJECT_DIR / "Adas_1"
ROAD_DAMAGE_DIR = PROJECT_DIR / "Adas_2" / "data"
DEBRIS_DIR = PROJECT_DIR / "Adas_3"

OUTPUT_DIR = PROJECT_DIR / "RoadGuardian_Dataset"


# ------------------------------------------------------------
# 2. FINAL ROADGUARDIAN CLASSES
# ------------------------------------------------------------

CLASS_NAMES = {
    0: "Pothole",
    1: "Crack",
    2: "Manhole",
    3: "Road_Debris",
    4: "Speed_Breaker"
}


# ------------------------------------------------------------
# 3. IMAGE EXTENSIONS
# ------------------------------------------------------------

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ------------------------------------------------------------
# 4. CREATE OUTPUT DIRECTORIES
# ------------------------------------------------------------

for split in ["train", "val", "test"]:

    (OUTPUT_DIR / split / "images").mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DIR / split / "labels").mkdir(
        parents=True,
        exist_ok=True
    )


# ------------------------------------------------------------
# 5. STATISTICS
# ------------------------------------------------------------

statistics = {
    "train": Counter(),
    "val": Counter(),
    "test": Counter()
}


# ------------------------------------------------------------
# HELPER: COPY IMAGE + LABEL
# ------------------------------------------------------------

def copy_pair(
    image_path,
    label_path,
    output_split,
    prefix,
    class_remap
):

    if not image_path.exists():
        print("WARNING: Image missing:", image_path)
        return False

    if not label_path.exists():
        print("WARNING: Label missing:", label_path)
        return False

    # Read original labels
    with open(label_path, "r", encoding="utf-8") as f:
        lines = [
            line.strip()
            for line in f.readlines()
            if line.strip()
        ]

    new_lines = []

    for line in lines:

        parts = line.split()

        if len(parts) < 5:
            print("WARNING: Invalid label:", label_path)
            continue

        old_class = int(parts[0])

        # Ignore classes not required
        if old_class not in class_remap:
            continue

        new_class = class_remap[old_class]

        # --------------------------------------------------------
        # CASE 1: Standard YOLO bounding box
        #
        # class x_center y_center width height
        # --------------------------------------------------------

        if len(parts) == 5:

            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

        # --------------------------------------------------------
        # CASE 2: Polygon annotation
        #
        # class x1 y1 x2 y2 x3 y3 ...
        #
        # Convert polygon -> bounding box
        # --------------------------------------------------------

        else:

            coordinates = list(
                map(float, parts[1:])
            )

            # Must have pairs of x,y coordinates
            if len(coordinates) % 2 != 0:
                print(
                    "WARNING: Invalid polygon label:",
                    label_path
                )
                continue

            xs = coordinates[0::2]
            ys = coordinates[1::2]

            x_min = min(xs)
            x_max = max(xs)

            y_min = min(ys)
            y_max = max(ys)

            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2

            width = x_max - x_min
            height = y_max - y_min

        # --------------------------------------------------------
        # Keep coordinates safely inside 0-1
        # --------------------------------------------------------

        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))

        new_line = (
            f"{new_class} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}"
        )

        new_lines.append(new_line)

        statistics[output_split][new_class] += 1

    # If none of the desired classes exist, don't copy image
    if not new_lines:
        return False

    # Prevent filename collisions
    new_name = prefix + image_path.name

    output_image = (
        OUTPUT_DIR /
        output_split /
        "images" /
        new_name
    )

    output_label = (
        OUTPUT_DIR /
        output_split /
        "labels" /
        (Path(new_name).stem + ".txt")
    )

    shutil.copy2(image_path, output_image)

    with open(output_label, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines) + "\n")

    return True


# ============================================================
# DATASET 1 - RAD
# ============================================================

print("\n==========================================")
print("PROCESSING DATASET 1 - RAD")
print("==========================================")

# RAD structure:
#
# Adas_1/
# └── images/
#     ├── train/
#     │   ├── images/
#     │   └── labels/
#     ├── valid/
#     │   ├── images/
#     │   └── labels/
#     └── test/
#         ├── images/
#         └── labels/
#
# RAD classes:
#
# 0 = HMV
# 1 = LMV
# 2 = Pedestrian
# 3 = RoadDamages
# 4 = SpeedBump
# 5 = UnsurfacedRoad
#
# We ONLY keep:
# 4 = SpeedBump -> RoadGuardian 4


rad_splits = {
    "train": "train",
    "val": "valid",
    "test": "test"
}


rad_count = 0

for output_split, rad_split in rad_splits.items():

    images_dir = RAD_DIR / "images" / rad_split / "images"
    labels_dir = RAD_DIR / "images" / rad_split / "labels"

    if not images_dir.exists():
        print("RAD image folder not found:", images_dir)
        continue

    if not labels_dir.exists():
        print("RAD label folder not found:", labels_dir)
        continue

    for image_path in images_dir.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = labels_dir / (image_path.stem + ".txt")

        copied = copy_pair(
            image_path,
            label_path,
            output_split,
            f"rad_{rad_split}_",
            {
                4: 4
            }
        )

        if copied:
            rad_count += 1

print("RAD useful images copied:", rad_count)


# ============================================================
# DATASET 2 - ROAD DAMAGE
# ============================================================

print("\n==========================================")
print("PROCESSING DATASET 2 - ROAD DAMAGE")
print("==========================================")

# Dataset 2:
#
# images/
# labels-YOLO/
#
# Classes:
#
# 0 = Pothole
# 1 = Crack
# 2 = Manhole
#
# These IDs already match RoadGuardian.
#
# We create:
# 70% train
# 20% val
# 10% test


images_dir = ROAD_DAMAGE_DIR / "images"
labels_dir = ROAD_DAMAGE_DIR / "labels-YOLO"

road_damage_images = []

for image_path in images_dir.iterdir():

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    label_path = labels_dir / (image_path.stem + ".txt")

    if label_path.exists():
        road_damage_images.append(
            (image_path, label_path)
        )
    else:
        print(
            "WARNING: Missing label for:",
            image_path.name
        )


# Shuffle reproducibly
random.seed(42)

random.shuffle(road_damage_images)

total = len(road_damage_images)

train_end = int(total * 0.70)
val_end = int(total * 0.90)

road_damage_splits = {
    "train": road_damage_images[:train_end],
    "val": road_damage_images[train_end:val_end],
    "test": road_damage_images[val_end:]
}


road_damage_count = 0

for split, pairs in road_damage_splits.items():

    for image_path, label_path in pairs:

        copied = copy_pair(
            image_path,
            label_path,
            split,
            f"road_damage_{split}_",
            {
                0: 0,
                1: 1,
                2: 2
            }
        )

        if copied:
            road_damage_count += 1


print(
    "Road Damage images copied:",
    road_damage_count
)


# ============================================================
# DATASET 3 - ROAD DEBRIS
# ============================================================

print("\n==========================================")
print("PROCESSING DATASET 3 - ROAD DEBRIS")
print("==========================================")

# Dataset 3:
#
# train/images
# train/labels
# valid/images
# valid/labels
# test/images
# test/labels
#
# Original:
#
# 0 = object
#
# RoadGuardian:
#
# 3 = Road_Debris


debris_splits = {
    "train": "train",
    "val": "valid",
    "test": "test"
}


debris_count = 0

for output_split, debris_split in debris_splits.items():

    images_dir = (
        DEBRIS_DIR /
        debris_split /
        "images"
    )

    labels_dir = (
        DEBRIS_DIR /
        debris_split /
        "labels"
    )

    if not images_dir.exists():
        print(
            "Debris image folder not found:",
            images_dir
        )
        continue

    if not labels_dir.exists():
        print(
            "Debris label folder not found:",
            labels_dir
        )
        continue

    for image_path in images_dir.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = labels_dir / (
            image_path.stem + ".txt"
        )

        copied = copy_pair(
            image_path,
            label_path,
            output_split,
            f"debris_{debris_split}_",
            {
                0: 3
            }
        )

        if copied:
            debris_count += 1


print(
    "Road Debris images copied:",
    debris_count
)


# ============================================================
# CREATE data.yaml
# ============================================================

yaml_content = """path: .

train: train/images
val: val/images
test: test/images

nc: 5

names:
  0: Pothole
  1: Crack
  2: Manhole
  3: Road_Debris
  4: Speed_Breaker
"""


yaml_path = OUTPUT_DIR / "data.yaml"

with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(yaml_content)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n")
print("==========================================")
print("ROADGUARDIAN DATASET CREATION COMPLETE")
print("==========================================")

print("\nFinal classes:")

for class_id, class_name in CLASS_NAMES.items():
    print(
        f"{class_id} -> {class_name}"
    )


print("\nObject counts:")

for split in ["train", "val", "test"]:

    print(f"\n{split.upper()}")

    for class_id, class_name in CLASS_NAMES.items():

        count = statistics[split][class_id]

        print(
            f"{class_id} - {class_name}: {count}"
        )


print("\nDataset location:")
print(OUTPUT_DIR)

print("\nDone!")