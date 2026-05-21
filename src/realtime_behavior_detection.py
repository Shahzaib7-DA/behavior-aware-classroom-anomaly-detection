import cv2
import numpy as np
import joblib
import os
from collections import deque

# =====================================
# LOAD MODEL & SCALER
# =====================================

MODEL_PATH = "../models/behavior_anomaly_model.pkl"

SCALER_PATH = "../models/behavior_scaler.pkl"

model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)

print("Behavioral Model Loaded ✅")

# =====================================
# SETTINGS
# =====================================

WINDOW_SIZE = 5

IMAGE_SIZE = (224, 224)

# =====================================
# FRAME BUFFER
# =====================================

frame_buffer = deque(maxlen=WINDOW_SIZE)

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

    # Save original frame
    display_frame = frame.copy()

    # ---------------------------------
    # PREPROCESSING
    # ---------------------------------

    resized = cv2.resize(
        frame,
        IMAGE_SIZE
    )

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    # Add frame to buffer
    frame_buffer.append(gray)

    # ---------------------------------
    # START ONLY WHEN BUFFER FULL
    # ---------------------------------

    if len(frame_buffer) == WINDOW_SIZE:

        frames = np.array(frame_buffer)

        # Current frame
        current_frame = frames[-1]

        # ---------------------------------
        # TEMPORAL VARIANCE
        # ---------------------------------

        temporal_var = np.var(
            frames,
            axis=0
        )

        mean_motion = np.mean(
            temporal_var
        )

        motion_stability = np.std(
            temporal_var
        )

        # ---------------------------------
        # FRAME DIFFERENCING
        # ---------------------------------

        avg_window = np.mean(
            frames,
            axis=0
        ).astype(np.uint8)

        diff = cv2.absdiff(
            current_frame,
            avg_window
        )

        motion_intensity = np.mean(diff)

        # ---------------------------------
        # EDGE DENSITY
        # ---------------------------------

        edges = cv2.Canny(
            current_frame,
            50,
            150
        )

        edge_density = (
            np.sum(edges > 0)
            / edges.size
        )

        # ---------------------------------
        # OPTICAL FLOW
        # ---------------------------------

        prev_frame = frames[-2]

        flow = cv2.calcOpticalFlowFarneback(
            prev_frame,
            current_frame,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0
        )

        magnitude, angle = cv2.cartToPolar(
            flow[..., 0],
            flow[..., 1]
        )

        flow_magnitude = np.mean(
            magnitude
        )

        # ---------------------------------
        # FEATURE VECTOR
        # ---------------------------------

        feature_vector = np.array([[
            mean_motion,
            motion_stability,
            motion_intensity,
            edge_density,
            flow_magnitude
        ]])

        # ---------------------------------
        # NORMALIZATION
        # ---------------------------------

        feature_scaled = scaler.transform(
            feature_vector
        )

        # ---------------------------------
        # PREDICTION
        # ---------------------------------

        score = model.decision_function(
            feature_scaled
        )[0]

        prediction = model.predict(
            feature_scaled
        )[0]

        # ---------------------------------
        # LABEL
        # ---------------------------------

        if prediction == -1:

            label = "ANOMALY DETECTED"

            color = (0, 0, 255)

        else:

            label = "NORMAL"

            color = (0, 255, 0)

        # ---------------------------------
        # DISPLAY TEXT
        # ---------------------------------

        cv2.putText(
            display_frame,
            f"{label}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        cv2.putText(
            display_frame,
            f"Score: {score:.4f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    # =====================================
    # SHOW WINDOW
    # =====================================

    cv2.imshow(
        "Real-Time Behavioral Detection",
        display_frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================================
# CLEANUP
# =====================================

cap.release()

cv2.destroyAllWindows()