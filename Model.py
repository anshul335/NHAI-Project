import cv2 
from ultralytics import YOLO
from config import (
    MODEL_WEIGHTS, CONFIDENCE_THRESHOLD, THREAT_LABELS,
    CAMERA_SOURCE, DISPLAY_WINDOW_NAME, TEXT_POSITION, QUIT_KEY,
)

model = YOLO(MODEL_WEIGHTS)
cam = cv2.VideoCapture(CAMERA_SOURCE)
if not cam.isOpened():
    print("camera not found ")
    exit()
while True:
    ret, frame = cam.read()
    if not ret:
        break 
    result = model(frame, conf = CONFIDENCE_THRESHOLD, verbose = False)
    curr_frame = result[0].plot()
    for box in result[0].boxes:
        currid = int(box.cls[0])
        curr_name = model.names[currid]
        if curr_name in THREAT_LABELS:
            cv2.putText(curr_frame, f"{curr_name} detected", TEXT_POSITION)
    cv2.imshow(DISPLAY_WINDOW_NAME, curr_frame)
    if cv2.waitKey(1) == ord(QUIT_KEY):
        break
cam.release()
cv2.destroyAllWindows()
