
from ultralytics import YOLO
from pathlib import Path

# Same validation image for both models
image_path = Path(
    r"C:\UAV_AI_Research\data\processed\visdrone_yolo\images\val\0000001_02999_d_0000005.jpg"
)

# Model trained on 10% of the training dataset
model_10 = YOLO(
    r"C:\UAV_AI_Research\runs\detect\runs\visdrone\visdron_30ep_10pct-2\weights\best.pt"
)

# Model trained on 20% of the training dataset
model_20 = YOLO(
    r"C:\UAV_AI_Research\runs\detect\runs\visdrone\visdron_30ep_20pct\weights\best.pt"
)

# Predict using the 10% model
model_10.predict(
    source=str(image_path),
    imgsz=640,
    conf=0.25,
    device="cpu",
    max_det=500,
    save=True,
    project=r"C:\UAV_AI_Research\runs\predict_comparison",
    name="model_10pct",
    exist_ok=True
)

# Predict using the 20% model
model_20.predict(
    source=str(image_path),
    imgsz=640,
    conf=0.25,
    device="cpu",
    max_det=500,
    save=True,
    project=r"C:\UAV_AI_Research\runs\predict_comparison",
    name="model_20pct",
    exist_ok=True
)

print("Comparison predictions completed.")
