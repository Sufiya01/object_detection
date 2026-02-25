import cv2
import matplotlib.pyplot as plt
import os

# =========================
# PATHS (LOCAL FILES)
# =========================
frozen_model = r"C:\Users\Data Engineer\Desktop\projects\OB\frozen_inference_graph.pb"
config_file = r"C:\Users\Data Engineer\Desktop\projects\OB\ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
labels_path = r"C:\Users\Data Engineer\Desktop\projects\OB\labels.txt"
image_path = r"C:\Users\Data Engineer\Desktop\projects\OB\boy.jpeg"

# =========================
# CHECK FILES EXIST
# =========================
print("Model exists:", os.path.exists(frozen_model))
print("Config exists:", os.path.exists(config_file))
print("Labels exists:", os.path.exists(labels_path))
print("Image exists:", os.path.exists(image_path))

# =========================
# LOAD MODEL
# =========================
model = cv2.dnn_DetectionModel(frozen_model, config_file)

model.setInputSize(320, 320)
model.setInputScale(1.0 / 127.5)
model.setInputMean((127.5, 127.5, 127.5))
model.setInputSwapRB(True)

# =========================
# LOAD LABELS
# =========================
classLabels = []
with open(labels_path, 'rt') as f:
    classLabels = f.read().rstrip('\n').split('\n')

print("Classes Loaded:", len(classLabels))


# =========================
# IMAGE TEST
# =========================
img = cv2.imread(image_path)

ClassIndex, confidence, bbox = model.detect(img, confThreshold=0.5)

font_scale = 2
font = cv2.FONT_HERSHEY_PLAIN

if ClassIndex is not None:
    for ClassInd, conf, boxes in zip(ClassIndex.flatten(), confidence.flatten(), bbox):
        cv2.rectangle(img, boxes, (255, 0, 0), 2)
        cv2.putText(img,
                    classLabels[ClassInd - 1],
                    (boxes[0] + 10, boxes[1] + 40),
                    font,
                    font_scale,
                    (0, 255, 0),
                    2)

cv2.imshow("Image Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()


# =========================
# WEBCAM DETECTION
# =========================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise IOError("Cannot open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    ClassIndex, confidence, bbox = model.detect(frame, confThreshold=0.55)

    if ClassIndex is not None:
        for ClassInd, conf, boxes in zip(ClassIndex.flatten(), confidence.flatten(), bbox):
            cv2.rectangle(frame, boxes, (255, 0, 0), 2)
            cv2.putText(frame,
                        classLabels[ClassInd - 1],
                        (boxes[0] + 10, boxes[1] + 40),
                        font,
                        font_scale,
                        (0, 255, 0),
                        2)

    cv2.imshow("Object Detection Webcam", frame)

    # press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()