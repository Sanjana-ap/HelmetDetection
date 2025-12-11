import cv2
from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Start webcam (0) or use video path
cap = cv2.VideoCapture(0)  # change to: ("yourvideo.mp4")

violation_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO prediction
    results = model(frame, stream=True)

    helmet_count = 0
    no_helmet_count = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])        # class id
            conf = float(box.conf[0])    # confidence
            x1, y1, x2, y2 = box.xyxy[0]  # bounding box

            label = model.names[cls]

            # Draw bounding box
            if label == "helmet":
                color = (0, 255, 0)     # green
                helmet_count += 1
            else:
                color = (0, 0, 255)     # red
                no_helmet_count += 1
                violation_count += 1    # Count violation

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Add text overlay
    cv2.putText(frame, f"Total Violations: {violation_count}",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 0, 255), 2)

    # Show output
    cv2.imshow("Helmet Detection & Violation Counter", frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
