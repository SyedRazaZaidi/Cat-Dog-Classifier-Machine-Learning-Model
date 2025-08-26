import os
from PIL import Image

def verify_images(root_dir):
    bad_files = []
    for subdir, _, files in os.walk(root_dir):
        for file in files:
            file_path = os.path.join(subdir, file)
            try:
                with Image.open(file_path) as img:
                    img.verify()  # check integrity
            except Exception as e:
                print(f"❌ Bad file removed: {file_path} ({e})")
                bad_files.append(file_path)
                try:
                    os.remove(file_path)
                except:
                    pass
    return bad_files

if __name__ == "__main__":
    train_bad = verify_images("dataset/train")
    val_bad = verify_images("dataset/validation")
    print(f"\n✅ Removed {len(train_bad)} bad training images and {len(val_bad)} bad validation images.")
