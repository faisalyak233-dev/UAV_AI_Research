
from pathlib import Path
from ultralytics import YOLO

# Load the best checkpoint from the 10-epoch training run
model_path = Path(
    "runs/detect/runs/visdrone/visdron_10ep_10pct/weights/best.pt"
)

model = YOLO(r"C:\UAV_AI_Research\runs\detect\runs\visdrone\visdron_30ep_20pct\weights\best.pt")

# Predict on images from the validation dataset
results = model.predict(
    source="data/processed/visdrone_yolo/images/val",
    imgsz=640,
    conf=0.25,
    device="cpu",
    save=True,
    project="runs/predict",
    name="visdrone_10ep_10pct",
    exist_ok=True
)

print("Prediction completed.")
