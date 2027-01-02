
from ultralytics import YOLO

# Load the pretrained YOLO26n model
model = YOLO("yolo26n.pt")

# Train using 100% of the training dataset
results = model.train(
    data="data/processed/visdrone_yolo/visdrone.yaml",
    epochs=30,
    imgsz=640,
    batch=4,
    device="cpu",
    fraction=1.0,
    workers=2,
    max_det=500,
    project="runs/visdrone",
    name="visdrone_30ep_100pct",
    exist_ok=False,
    plots=True
)

print("VisDrone 100% training completed.")
