import os
import shutil
import random

def split_data(src, train_dir, val_dir, split_size=0.8):
    for category in ["Cat", "Dog"]:
        src_folder = os.path.join(src, category)
        train_folder = os.path.join(train_dir, category)
        val_folder = os.path.join(val_dir, category)

        os.makedirs(train_folder, exist_ok=True)
        os.makedirs(val_folder, exist_ok=True)

        files = [f for f in os.listdir(src_folder) if os.path.isfile(os.path.join(src_folder, f))]
        random.shuffle(files)

        split_idx = int(len(files) * split_size)
        train_files, val_files = files[:split_idx], files[split_idx:]

        for f in train_files:
            shutil.copy(os.path.join(src_folder, f), os.path.join(train_folder, f))
        for f in val_files:
            shutil.copy(os.path.join(src_folder, f), os.path.join(val_folder, f))

if __name__ == "__main__":
    split_data("dataset/PetImages", "dataset/train", "dataset/validation")
    print("✅ Dataset split into train and validation folders.")
