import cv2
import os
from tqdm import tqdm

# =====================================
# CONFIGURATION
# =====================================

VIDEO_FOLDER = "../dataset/normal_behavior"
OUTPUT_FOLDER = "../extracted_frames/normal_behavior"

FRAME_SKIP = 10
# Saves every 10th frame
# (~3 FPS if video is 30 FPS)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================
# GET VIDEO FILES
# =====================================

video_files = [
    f for f in os.listdir(VIDEO_FOLDER)
    if f.endswith(".mp4")
]

total_saved = 0

# =====================================
# PROCESS EACH VIDEO
# =====================================

for video_name in video_files:

    video_path = os.path.join(VIDEO_FOLDER, video_name)

    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nProcessing Video: {video_name}")

    frame_idx = 0
    saved_count = 0

    with tqdm(total=total_frames) as pbar:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Save every Nth frame
            if frame_idx % FRAME_SKIP == 0:

                filename = (
                    f"{video_name[:-4]}"
                    f"_frame_{saved_count:06d}.jpg"
                )

                save_path = os.path.join(
                    OUTPUT_FOLDER,
                    filename
                )

                cv2.imwrite(save_path, frame)

                saved_count += 1
                total_saved += 1

            frame_idx += 1
            pbar.update(1)

    cap.release()

    print(f"Saved Frames: {saved_count}")

print(f"\nTOTAL FRAMES SAVED: {total_saved}")