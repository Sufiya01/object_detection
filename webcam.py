from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8m.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise IOError("Cannot open webcam")

# Button coordinates
button_start = (20, 20)
button_end = (150, 70)

stop_clicked = False

# Mouse callback function
def mouse_click(event, x, y, flags, param):
    global stop_clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        # Check if click inside button area
        if button_start[0] < x < button_end[0] and button_start[1] < y < button_end[1]:
            stop_clicked = True


cv2.namedWindow("YOLOv8 Webcam Detection")
cv2.setMouseCallback("YOLOv8 Webcam Detection", mouse_click)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(
        source=frame,
        conf=0.6,
        iou=0.5,
        verbose=False
    )

    annotated_frame = results[0].plot()

    # Draw STOP button
    cv2.rectangle(annotated_frame, button_start, button_end, (0, 0, 255), -1)
    cv2.putText(annotated_frame, "STOP",
                (40, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2)

    cv2.imshow("YOLOv8 Webcam Detection", annotated_frame)

    # If button clicked → exit
    if stop_clicked:
        break

    # Backup keyboard exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()