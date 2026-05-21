import numpy as np
import joblib
import os

from sklearn.ensemble import IsolationForest

# =====================================
# PATHS
# =====================================

FEATURE_PATH = "../models/behavior_features.npy"

MODEL_FOLDER = "../models"

# =====================================
# LOAD FEATURES
# =====================================

print("Loading behavioral features...")

X_train = np.load(FEATURE_PATH)

print(f"Training Data Shape: {X_train.shape}")

# =====================================
# CREATE MODEL
# =====================================

model = IsolationForest(

    n_estimators=300,

    contamination=0.02,

    random_state=42,

    n_jobs=-1
)

# =====================================
# TRAIN MODEL
# =====================================

print("\nTraining Behavioral Isolation Forest...")

model.fit(X_train)

print("Behavioral Model Training Complete ✅")

# =====================================
# SAVE MODEL
# =====================================

model_path = os.path.join(
    MODEL_FOLDER,
    "behavior_anomaly_model.pkl"
)

joblib.dump(model, model_path)

print(f"\nModel Saved At:")
print(model_path)

print("\nBehavioral Training Finished 🚀")