
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "visdrone_yolo"
    / "visdrone.yaml"
)

MODEL_PATH = PROJECT_ROOT / "yolo26n.pt"

print("Dataset configuration:", DATA_YAML)
print("Dataset YAML exists:", DATA_YAML.exists())

if not DATA_YAML.exists():
    raise FileNotFoundError(DATA_YAML)

print("\nLoading pretrained YOLO model...")
model = YOLO(str(MODEL_PATH))

print("\nRunning a small dataset validation check...")

metrics = model.val(
    data=str(DATA_YAML),
    imgsz=640,
    batch=1,
    device="cpu",
    workers=0,
    fraction=0.02,
    plots=False
)

print("\nDataset validation check completed.")
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
