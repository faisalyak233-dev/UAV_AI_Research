
from pathlib import Path
from ultralytics import YOLO

# Folder containing validation images
val_folder = Path(
    r"C:\UAV_AI_Research\data\processed\visdrone_yolo\images\val"
)

# Use the same 10 validation images for both models
image_names = [
    "0000001_02999_d_0000005.jpg",
    "0000001_03499_d_0000006.jpg",
    "0000001_03999_d_0000007.jpg",
    "0000001_04527_d_0000008.jpg",
    "0000001_05249_d_0000009.jpg",
    "0000001_05499_d_0000010.jpg",
    "0000001_05999_d_0000011.jpg",
    "0000001_07999_d_0000012.jpg",
    "0000001_08414_d_0000013.jpg",
    "0000021_00000_d_0000001.jpg",
]

# Confirm all images exist
images = [val_folder / name for name in image_names]

missing = [str(path) for path in images if not path.exists()]
if missing:
    print("These images were not found:")
    for path in missing:
        print(path)
    raise FileNotFoundError("Please check the validation image paths.")

# Load the two trained checkpoints
model_10 = YOLO(
    r"C:\UAV_AI_Research\runs\detect\runs\visdrone\visdron_30ep_10pct-2\weights\best.pt"
)

model_20 = YOLO(
    r"C:\UAV_AI_Research\runs\detect\runs\visdrone\visdron_30ep_20pct\weights\best.pt"
)

# Predict using identical settings
common_settings = {
    "imgsz": 640,
    "conf": 0.25,
    "device": "cpu",
    "max_det": 500,
    "save": True,
}

print("Running predictions with the 10% model...")

model_10.predict(
    source=[str(path) for path in images],
    project="runs/checkpoint_comparison",
    name="10pct",
    exist_ok=True,
    **common_settings
)

print("Running predictions with the 20% model...")

model_20.predict(
    source=[str(path) for path in images],
    project="runs/checkpoint_comparison",
    name="20pct",
    exist_ok=True,
    **common_settings
)

print("All 10-image checkpoint comparisons completed.")
