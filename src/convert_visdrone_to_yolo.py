
from pathlib import Path
import shutil
import cv2

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Original dataset
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "visdrone2019-det"

# Converted dataset
OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "visdrone_yolo"
)

SPLITS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
}

CLASS_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def convert_annotation(annotation_path, image_path, label_path):
    # Read image dimensions
    image = cv2.imread(str(image_path))

    if image is None:
        print("WARNING: Could not read image:", image_path.name)
        return 0

    height, width = image.shape[:2]
    converted_count = 0

    yolo_lines = []

    with annotation_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip().rstrip(",")

            if not line:
                continue

            values = line.split(",")

            if len(values) != 8:
                print(
                    "WARNING: Invalid annotation:",
                    annotation_path.name
                )
                continue

            x, y, box_w, box_h, score, category, truncation, occlusion = (
                int(value) for value in values
            )

            # Exclude ignored or invalid annotations
            if score != 1:
                continue

            # Keep only the 10 standard VisDrone classes
            if category < 1 or category > 10:
                continue

            # Exclude invalid bounding boxes
            if box_w <= 0 or box_h <= 0:
                continue

            # Convert original category ID to YOLO class ID
            class_id = category - 1

            # Convert bounding box to corner coordinates
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + box_w)
            y2 = min(height, y + box_h)

            clipped_w = x2 - x1
            clipped_h = y2 - y1

            if clipped_w <= 0 or clipped_h <= 0:
                continue

            # YOLO requires normalized center coordinates
            x_center = (x1 + clipped_w / 2) / width
            y_center = (y1 + clipped_h / 2) / height
            normalized_w = clipped_w / width
            normalized_h = clipped_h / height

            yolo_lines.append(
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{normalized_w:.6f} "
                f"{normalized_h:.6f}"
            )

            converted_count += 1

    label_path.write_text(
        "\n".join(yolo_lines),
        encoding="utf-8"
    )

    return converted_count


def convert_split(split_name, original_folder):
    source_root = RAW_ROOT / original_folder

    source_images = source_root / "images"
    source_annotations = source_root / "annotations"

    output_images = OUTPUT_ROOT / "images" / split_name
    output_labels = OUTPUT_ROOT / "labels" / split_name

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_files = sorted(source_images.glob("*.jpg"))

    total_objects = 0
    converted_images = 0

    print(f"\nConverting {split_name} set...")
    print("Images found:", len(image_files))

    for image_path in image_files:
        annotation_path = (
            source_annotations / f"{image_path.stem}.txt"
        )

        if not annotation_path.exists():
            print("WARNING: Missing annotation:", image_path.name)
            continue

        output_image = output_images / image_path.name
        output_label = output_labels / f"{image_path.stem}.txt"

        # Copy image without modifying the original
        shutil.copy2(image_path, output_image)

        object_count = convert_annotation(
            annotation_path,
            image_path,
            output_label
        )

        total_objects += object_count
        converted_images += 1

    print("Images converted:", converted_images)
    print("Valid objects converted:", total_objects)


# Convert training and validation sets
for split_name, folder_name in SPLITS.items():
    convert_split(split_name, folder_name)


# Create YOLO dataset configuration
yaml_path = OUTPUT_ROOT / "visdrone.yaml"

yaml_content = f"""path: {OUTPUT_ROOT.as_posix()}
train: images/train
val: images/val

names:
"""

for class_id, class_name in enumerate(CLASS_NAMES):
    yaml_content += f"  {class_id}: {class_name}\n"

yaml_path.write_text(yaml_content, encoding="utf-8")

print("\nYOLO conversion completed.")
print("Dataset configuration:", yaml_path)
