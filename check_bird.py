from ultralytics import YOLO

threshold = 0.6
model = YOLO("yolo26n.pt")

def is_a_bird(photo):
    results = model(photo,verbose=False)
    result = results[0]
    if len(result.boxes) == 0:
        return False
    else:
        confidence = result.boxes.conf[0].item()
        class_id = int(result.boxes.cls[0])
        class_name = model.names[class_id]
        if confidence >= threshold and class_name == 'bird':
            return True
        else:
            return False

