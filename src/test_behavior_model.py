import cv2
import os
import numpy as np
import joblib
import matplotlib.pyplot as plt

# =====================================
# PATHS
# =====================================

TEST_FOLDER = "../dataset/anomaly_behavior"

MODEL_PATH = "../models/behavior_anomaly_model.pkl"

SCALER_PATH = "../models/behavior_scaler.pkl"

ANOMALY_FOLDER = "../saved_behavior_anomalies"

os.makedirs(ANOMALY_FOLDER, exist_ok=True)

# =====================================
# LOAD MODEL & SCALER
# =====================================

model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)

print("Behavioral Model Loaded ✅")

# =====================================
# SETTINGS
# =====================================

WINDOW_SIZE = 5

FRAME_SKIP = 10

IMAGE_SIZE = (224, 224)

# =====================================
# GET VIDEO
# =====================================

video_files = [
    f for f in os.listdir(TEST_FOLDER)
    if f.endswith(".mp4")
]

video_path = os.path.join(
    TEST_FOLDER,
    video_files[0]
)

print(f"\nTesting Video:")
print(video_files[0])

# =====================================
# READ VIDEO
# =====================================

cap = cv2.VideoCapture(video_path)

frames = []

original_frames = []

frame_idx = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_idx % FRAME_SKIP == 0:

        original_frames.append(frame.copy())

        # Resize
        frame = cv2.resize(
            frame,
            IMAGE_SIZE
        )

        # Grayscale
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        frames.append(gray)

    frame_idx += 1

cap.release()

frames = np.array(frames)

print(f"\nFrames Processed: {len(frames)}")

# =====================================
# FEATURE EXTRACTION
# =====================================

features = []

for i in range(WINDOW_SIZE, len(frames)):

    window = frames[i-WINDOW_SIZE:i]

    current_frame = frames[i]

    # ---------------------------------
    # TEMPORAL VARIANCE
    # ---------------------------------

    temporal_var = np.var(
        window,
        axis=0
    )

    mean_motion = np.mean(temporal_var)

    # ---------------------------------
    # MOTION STABILITY
    # ---------------------------------

    motion_stability = np.std(
        temporal_var
    )

    # ---------------------------------
    # FRAME DIFFERENCING
    # ---------------------------------

    avg_window = np.mean(
        window,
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

    prev_frame = frames[i-1]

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

    flow_magnitude = np.mean(magnitude)

    # ---------------------------------
    # FEATURE VECTOR
    # ---------------------------------

    feature_vector = [
        mean_motion,
        motion_stability,
        motion_intensity,
        edge_density,
        flow_magnitude
    ]

    features.append(feature_vector)

features = np.array(features)

print(f"\nFeature Shape: {features.shape}")

# =====================================
# NORMALIZATION
# =====================================

features_scaled = scaler.transform(features)

# =====================================
# PREDICTIONS
# =====================================

scores = model.decision_function(
    features_scaled
)

predictions = model.predict(
    features_scaled
)

# =====================================
# THRESHOLD
# =====================================

threshold = np.percentile(
    scores,
    2
)

anomalies = scores < threshold

print(f"\nTotal Samples: {len(scores)}")

print(f"Anomalies Detected: {np.sum(anomalies)}")

# =====================================
# SAVE ANOMALY FRAMES
# =====================================

saved_count = 0

for i, is_anomaly in enumerate(anomalies):

    if is_anomaly:

        frame_index = i + WINDOW_SIZE

        anomaly_frame = original_frames[
            frame_index
        ]

        # Add label
        cv2.putText(
            anomaly_frame,
            "ANOMALY DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        filename = (
            f"behavior_anomaly_"
            f"{saved_count:04d}.jpg"
        )

        save_path = os.path.join(
            ANOMALY_FOLDER,
            filename
        )

        cv2.imwrite(
            save_path,
            anomaly_frame
        )

        saved_count += 1

print(f"\nSaved Anomaly Frames: {saved_count}")

# =====================================
# PLOT SCORES
# =====================================

plt.figure(figsize=(14,5))

plt.plot(scores)

plt.axhline(
    threshold,
    linestyle='--'
)

plt.title(
    "Behavioral Anomaly Scores"
)

plt.xlabel("Frame Window")

plt.ylabel("Anomaly Score")

plt.show()