import cv2
from ultralytics import YOLO

# =====================================
# LOAD YOLOv8 MODEL
# =====================================

model = YOLO("yolov8n.pt")

print("YOLOv8 Loaded ✅")

# =====================================
# OPEN WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Error opening webcam")

    exit()

print("Webcam Started ✅")

# =====================================
# MAIN LOOP
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # =================================
    # YOLO DETECTION
    # =================================

    results = model(frame)

    # =================================
    # PROCESS DETECTIONS
    # =================================

    for result in results:

        boxes = result.boxes

        for box in boxes:

            # Class ID
            cls = int(box.cls[0])

            # YOLO class 0 = person
            if cls == 0:

                # Bounding box coordinates
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                # Confidence
                confidence = float(
                    box.conf[0]
                )

                # Draw rectangle
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Label
                label = (
                    f"Person "
                    f"{confidence:.2f}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    # =================================
    # SHOW OUTPUT
    # =================================

    cv2.imshow(
        "YOLOv8 Human Detection",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================================
# CLEANUP
# =====================================

cap.release()

cv2.destroyAllWindows()