import cv2
import os
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
import joblib

# =====================================
# PATHS
# =====================================

FRAME_FOLDER = "../extracted_frames_preprocessed/normal_behavior"

MODEL_FOLDER = "../models"

os.makedirs(MODEL_FOLDER, exist_ok=True)

# =====================================
# SETTINGS
# =====================================

WINDOW_SIZE = 5

# =====================================
# LOAD FRAMES
# =====================================

image_files = sorted([
    f for f in os.listdir(FRAME_FOLDER)
    if f.endswith(".jpg")
])

frames = []

print("Loading frames...")

for image_name in tqdm(image_files):

    image_path = os.path.join(
        FRAME_FOLDER,
        image_name
    )

    img = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    frames.append(img)

frames = np.array(frames)

print(f"\nTotal Frames Loaded: {len(frames)}")

# =====================================
# FEATURE EXTRACTION
# =====================================

features = []

print("\nExtracting behavioral features...")

for i in tqdm(range(WINDOW_SIZE, len(frames))):

    # ---------------------------------
    # TEMPORAL WINDOW
    # ---------------------------------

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

    motion_stability = np.std(temporal_var)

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

# =====================================
# CONVERT TO NUMPY ARRAY
# =====================================

features = np.array(features)

print(f"\nFeature Shape: {features.shape}")

# =====================================
# NORMALIZATION
# =====================================

scaler = StandardScaler()

features_scaled = scaler.fit_transform(features)

# =====================================
# SAVE SCALER
# =====================================

joblib.dump(
    scaler,
    os.path.join(
        MODEL_FOLDER,
        "behavior_scaler.pkl"
    )
)

# =====================================
# SAVE FEATURES
# =====================================

np.save(
    os.path.join(
        MODEL_FOLDER,
        "behavior_features.npy"
    ),
    features_scaled
)

print("\nBehavioral Feature Extraction Complete ✅")
print("Scaler Saved ✅")
print("Features Saved ✅")