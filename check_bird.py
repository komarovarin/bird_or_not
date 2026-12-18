from ultralytics import YOLO

threshold = 0.6
model = YOLO("yolo26n.pt")

def is_a_bird(photo, limit=threshold):
    results = model(photo,verbose=False)
    result = results[0]
    for box in result.boxes:
        confidence = box.conf[0].item()
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        if confidence >= limit and class_name == 'bird':
            return True
    return False

