from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.train(
    data="RoadGuardian_Dataset/data.yaml",
    epochs=20,
    imgsz=416,
    batch=8,
    device="cpu",
    project="runs",
    name="roadguardian_20ep"
)

print("Training completed successfully!")