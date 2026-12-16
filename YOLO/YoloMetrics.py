from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"

# Load trained model
model = YOLO(str(MODEL_PATH))

# Validate model
metrics = model.val(data="data.yaml")

# Print metrics
print("\n========== MODEL METRICS ==========")
print(f"mAP50:       {metrics.box.map50:.4f}")
print(f"mAP50-95:    {metrics.box.map:.4f}")
print(f"Precision:   {metrics.box.mp:.4f}")
print(f"Recall:      {metrics.box.mr:.4f}")
print("===================================")