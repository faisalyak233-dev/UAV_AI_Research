
from ultralytics import YOLO

model = YOLO(
    r"C:\UAV_AI_Research\runs\detect\runs\visdrone\visdron_30ep_10pct-2\weights\best.pt"
)

metrics = model.val(
    data="data/processed/visdrone_yolo/visdrone.yaml",
    imgsz=640,
    batch=4,
    device="cpu",
    max_det=500
)

print("Validation completed.")
print(metrics.results_dict)

