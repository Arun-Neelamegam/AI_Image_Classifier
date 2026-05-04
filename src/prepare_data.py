import os
import shutil

IMAGE_DIR = "C:/Data/construction image/train/images"
LABEL_DIR = "C:/Data/construction image/train/labels"

OUTPUT_DIR = "data/train"

CLASS_MAP = {
    "0": "helmet",
    "1": "no_helmet"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

for file in os.listdir(LABEL_DIR):
    label_path = os.path.join(LABEL_DIR, file)
    
    with open(label_path, "r") as f:
        lines = f.readlines()
    
    if not lines:
        continue
    
    class_id = lines[0].split()[0]
    class_name = CLASS_MAP.get(class_id, "unknown")
    
    class_folder = os.path.join(OUTPUT_DIR, class_name)
    os.makedirs(class_folder, exist_ok=True)
    
    image_file = file.replace(".txt", ".jpg")
    src_img = os.path.join(IMAGE_DIR, image_file)
    dst_img = os.path.join(class_folder, image_file)
    
    if os.path.exists(src_img):
        shutil.copy(src_img, dst_img)