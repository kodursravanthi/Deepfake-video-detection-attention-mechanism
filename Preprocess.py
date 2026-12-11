import cv2
import os

# CONFIGURATION
source_folder = "Dataset"  # Where your .mp4 files are currently (e.g., inside Dataset/Fake)
output_folder = "Dataset_Frames" # Where the images will be saved

def extract_frames(input_dir, output_dir):
    # Check if Fake/Real subfolders exist
    for category in ["Fake", "Real"]:
        path = os.path.join(input_dir, category)
        out_path = os.path.join(output_dir, category)
        
        if not os.path.exists(out_path):
            os.makedirs(out_path)
            
        if os.path.exists(path):
            print(f"Processing {category} videos...")
            for video_name in os.listdir(path):
                if video_name.endswith(('.mp4', '.avi', '.mov')):
                    video_path = os.path.join(path, video_name)
                    cap = cv2.VideoCapture(video_path)
                    
                    frame_count = 0
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        # Save 1 frame every 30 frames (to save space)
                        if frame_count % 30 == 0:
                            # Save as .jpg
                            save_name = f"{os.path.splitext(video_name)[0]}_frame{frame_count}.jpg"
                            cv2.imwrite(os.path.join(out_path, save_name), frame)
                        
                        frame_count += 1
                    cap.release()
    print("Done! Update your Train.py to point to 'Dataset_Frames'")

# Run extraction
extract_frames(source_folder, output_folder)
