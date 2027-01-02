
from pathlib import Path

# Project dataset location
DATASET_ROOT = Path("data/raw/visdrone2019-det")

SPLITS = {
    "train": DATASET_ROOT / "VisDrone2019-DET-train",
    "val": DATASET_ROOT / "VisDrone2019-DET-val",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def inspect_split(name, split_path):
    image_dir = split_path / "images"
    annotation_dir = split_path / "annotations"

    print(f"\n--- {name.upper()} SET ---")

    if not image_dir.exists():
        print("ERROR: Images folder not found:", image_dir)
        return

    if not annotation_dir.exists():
        print("ERROR: Annotations folder not found:", annotation_dir)
        return

    images = [
        file for file in image_dir.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    annotations = [
        file for file in annotation_dir.iterdir()
        if file.is_file() and file.suffix.lower() == ".txt"
    ]

    image_stems = {file.stem for file in images}
    annotation_stems = {file.stem for file in annotations}

    missing_annotations = image_stems - annotation_stems
    missing_images = annotation_stems - image_stems

    print("Images:", len(images))
    print("Annotation files:", len(annotations))
    print("Images without annotations:", len(missing_annotations))
    print("Annotations without images:", len(missing_images))

    # Display a few annotation lines for inspection
    if annotations:
        sample_file = sorted(annotations)[0]

        print("\nSample annotation file:", sample_file.name)

        with sample_file.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if line_number > 5:
                    break
                print(line.strip())


for split_name, split_path in SPLITS.items():
    inspect_split(split_name, split_path)

print("\nDataset inspection completed.")
