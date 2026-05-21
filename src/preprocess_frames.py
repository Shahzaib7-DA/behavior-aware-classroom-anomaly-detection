import cv2
import os
from tqdm import tqdm

# =====================================
# PATHS
# =====================================

INPUT_FOLDER = "../extracted_frames/normal_behavior"
OUTPUT_FOLDER = "../extracted_frames_preprocessed/normal_behavior"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================
# SETTINGS
# =====================================

IMAGE_SIZE = (224, 224)

# =====================================
# GET ALL FRAMES
# =====================================

image_files = [
    f for f in os.listdir(INPUT_FOLDER)
    if f.endswith(".jpg")
]

print(f"Total Frames Found: {len(image_files)}")

# =====================================
# PROCESS FRAMES
# =====================================

for image_name in tqdm(image_files):

    image_path = os.path.join(INPUT_FOLDER, image_name)

    # Read image
    img = cv2.imread(image_path)

    # Resize
    img = cv2.resize(img, IMAGE_SIZE)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Save processed image
    save_path = os.path.join(
        OUTPUT_FOLDER,
        image_name
    )

    cv2.imwrite(save_path, gray)

print("\nPreprocessing Complete ✅")