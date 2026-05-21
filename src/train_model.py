import numpy as np
import joblib
import os

from sklearn.ensemble import IsolationForest

# =====================================
# PATHS
# =====================================

FEATURE_PATH = "../models/features.npy"

MODEL_FOLDER = "../models"

# =====================================
# LOAD FEATURES
# =====================================

print("Loading features...")

X_train = np.load(FEATURE_PATH)

print(f"Training Data Shape: {X_train.shape}")

# =====================================
# CREATE MODEL
# =====================================

model = IsolationForest(

    n_estimators=200,

    contamination=0.05,

    random_state=42,

    n_jobs=-1
)

# =====================================
# TRAIN MODEL
# =====================================

print("\nTraining Isolation Forest...")

model.fit(X_train)

print("Model Training Complete ✅")

# =====================================
# SAVE MODEL
# =====================================

model_path = os.path.join(
    MODEL_FOLDER,
    "anomaly_model.pkl"
)

joblib.dump(model, model_path)

print(f"\nModel Saved at:")
print(model_path)

print("\nTraining Finished Successfully 🚀")