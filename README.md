Hello, this is the readme file to zour csc 110 project
# Cell 3 — CSC 110 Lab: Object Detection with YOLO
from ultralytics import YOLO

# Load the smallest, fastest YOLOv8 model (Nano)
model = YOLO("yolov8n.pt")

# ⚠️ CHANGE "your_photo.jpg" to match your exact file name from Cell 2!
image_name = "your_photo.jpg" 

# Run object detection
results = model(image_name)

print("\n========== DETECTION RESULTS ==========")
for result in results:
    boxes = result.boxes
    if len(boxes) == 0:
        print("No objects were detected in the image.")
    else:
        print(f"Number of objects detected: {len(boxes)}\n")
        for i, box in enumerate(boxes):
            class_id = int(box.cls)
            object_name = result.names[class_id]
            confidence = float(box.conf) * 100
            print(f"Object {i+1}: {object_name}")
            print(f"   Confidence: {confidence:.1f}%")
            print()
print("========================================")
print("Lab complete! Great job!")
