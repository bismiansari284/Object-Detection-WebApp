from ultralytics import YOLO
from flask import Flask, request, jsonify, Response, render_template
import cv2
import numpy as np
import threading

app = Flask(__name__)
model = YOLO("best.pt")  # Load YOLO model

# Stop event for real-time detection
stop_event = threading.Event()
detection_thread = None  # Keep track of detection thread


@app.route("/")
def index():
    """Loads the web interface."""
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    """Detects objects in an uploaded image and returns input & output images."""
    if "image_file" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files["image_file"].read()  # Read file only once
    np_image = np.frombuffer(image_file, np.uint8)
    image = cv2.imdecode(np_image, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"error": "Invalid image format"}), 400

    # Save input image
    cv2.imwrite("static/input.jpg", image)

    # Run YOLO object detection
    results = model(image)

    for result in results:
        for box in result.boxes:
            prob = round(box.conf[0].item(), 2)
            class_id = int(box.cls[0].item())
            label = result.names[class_id]

            if label.lower() in ["caries", "cavity"] and prob >= 0.6:  # Only detect caries & cavity
                x1, y1, x2, y2 = [int(coord) for coord in box.xyxy[0].tolist()]
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(image, f"{label} {prob:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Save output image
    cv2.imwrite("static/output.jpg", image)

    return jsonify({"input": "static/input.jpg", "output": "static/output.jpg"})


def generate_frames():
    """Handles real-time detection from webcam."""
    global detection_thread
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        success, frame = cap.read()
        if not success or stop_event.is_set():
            break

        results = model(frame)

        for result in results:
            for box in result.boxes:
                prob = round(box.conf[0].item(), 2)
                class_id = int(box.cls[0].item())
                label = result.names[class_id]

                if label.lower() in ["caries", "cavity"] and prob >= 0.6:  # Only detect caries & cavity
                    x1, y1, x2, y2 = [int(coord) for coord in box.xyxy[0].tolist()]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(frame, f"{label} {prob:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

    cap.release()


@app.route("/start_realtime")
def start_realtime():
    """Starts real-time detection."""
    global detection_thread
    if detection_thread and detection_thread.is_alive():
        return jsonify({"message": "Real-time detection already running"}), 400

    stop_event.clear()
    detection_thread = threading.Thread(target=generate_frames)
    detection_thread.start()
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stop_realtime")
def stop_realtime():
    """Stops real-time detection and resets the system."""
    stop_event.set()
    return jsonify({"message": "Real-time detection stopped"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
