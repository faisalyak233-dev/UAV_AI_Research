
from pathlib import Path
import random
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "visdrone_yolo"
)

IMAGE_DIR = DATASET_ROOT / "images" / "train"
LABEL_DIR = DATASET_ROOT / "labels" / "train"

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

# Select a few images for visual verification
random.seed(42)

image_files = sorted(IMAGE_DIR.glob("*.jpg"))

if not image_files:
    raise FileNotFoundError(
        f"No images found in {IMAGE_DIR}"
    )

sample_images = random.sample(
    image_files,
    min(5, len(image_files))
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for image_path in sample_images:
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path.name)
        continue

    height, width = image.shape[:2]

    if not label_path.exists():
        print("Missing label:", label_path.name)
        continue

    with label_path.open("r", encoding="utf-8") as file:
        for line in file:
            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])
            x_center, y_center, box_w, box_h = (
                float(value) for value in values[1:]
            )

            # Convert normalized YOLO coordinates
            # back to image pixel coordinates
            x_center *= width
            y_center *= height
            box_w *= width
            box_h *= height

            x1 = int(x_center - box_w / 2)
            y1 = int(y_center - box_h / 2)
            x2 = int(x_center + box_w / 2)
            y2 = int(y_center + box_h / 2)

            # Draw bounding box
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

            if 0 <= class_id < len(CLASS_NAMES):
                class_name = CLASS_NAMES[class_id]
            else:
                class_name = "unknown"

            cv2.putText(
                image,
                class_name,
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1
            )

    output_path = OUTPUT_DIR / f"verified_{image_path.name}"

    cv2.imwrite(str(output_path), image)

    print("Saved:", output_path)

print("\nVisual verification images created.")
