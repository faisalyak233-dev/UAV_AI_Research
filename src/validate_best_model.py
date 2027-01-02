
from pathlib import Path
from ultralytics import YOLO

model_path = Path(
    r"C:\UAV_AI_Research\runs\detect\runs\visdrone\visdron_30ep_10pct-2\weights\best.pt"
)

print("Checkpoint path:", model_path)
print("Checkpoint exists:", model_path.exists())

model = YOLO(str(model_path))

print("Loaded model checkpoint:", model.ckpt_path)

metrics = model.val(
    data="data/processed/visdrone_yolo/visdrone.yaml",
    imgsz=640,
    batch=4,
    device="cpu",
    max_det=500
)

print("Validation completed.")
print(metrics.results_dict)

