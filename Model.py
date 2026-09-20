import cv2 
from ultralytics import YOLO

model = YOLO("best.pt")
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("camera not found ")
    exit()
while True:
    ret, frame = cam.read()
    if not ret:
        break 
    result = model(frame, conf = 0.4, verbose = False)
    curr_frame = result[0].plot()
    for box in result[0].boxes:
        currid = int(box.cls[0])
        curr_name = model.names[currid]
        if curr_name == "fire" or curr_name == "smoke":
            cv2.putText(curr_frame, f"{curr_name} detected",(20,50))
    cv2.imshow("Fire and smoke detector ",curr_frame)
    if cv2.waitKey(1) == ord("q"):
        break
cam.release()
cv2.destroyAllWindows()
