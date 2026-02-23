import cv2
from ultralytics import YOLO

# Load the pre-trained YOLO model for cavity detection
model = YOLO("best.pt")

def detect_objects_on_frame(frame):
    """
    Function receives a video frame,
    passes it through YOLOv8 neural network
    and returns an array of detected objects
    and their bounding boxes.
    :param frame: Input video frame
    :return: Array of bounding boxes in format [[x1, y1, x2, y2, object_type, probability], ..]
    """
    results = model.predict(frame)
    result = results[0]
    output = []
    for box in result.boxes:
        x1, y1, x2, y2 = [
            round(x) for x in box.xyxy[0].tolist()
        ]
        class_id = box.cls[0].item()
        if class_id != 0:  # Assuming 0 is the class ID for cavities
            continue
        prob = round(box.conf[0].item(), 2)
        output.append([
            x1, y1, x2, y2, result.names[class_id], prob
        ])
    return output

def main():
    # Open a connection to the webcam (0 is the default camera)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    while True:
        # Capture frame-by-frame
        success, frame = cap.read()
        if not success:
            print("Error: Could not read frame.")
            break

        # Detect objects on the current frame
        detections = detect_objects_on_frame(frame)
        
        # Draw bounding boxes on the frame
        for (x1, y1, x2, y2, label, confidence) in detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f'{label} {confidence}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        
        # Display the resulting frame
        cv2.imshow('Cavity Detection', frame)

        # Break the loop if 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release the capture and close any OpenCV windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
