import os
import random
import shutil

output_folder_name="Brain_data_seperated"

class seperate_brain_data:
    def __init__(self, data, destination_base_path):
        self.data = data
        destination_base_path = os.path.dirname(os.path.normpath(data))
        self.output_root = os.path.join(destination_base_path, output_folder_name)

    def separate_data(self, base_path=None):
        print(f"creating directories in {self.output_root}")
        split_paths = {}
        for folder_name in ("train", "val", "test"):
            split_path = os.path.join(self.output_root, folder_name)
            os.makedirs(split_path, exist_ok=True)
            split_paths[folder_name] = split_path

        return split_paths

    def split_category(self, category_name, train_ratio=0.6, val_ratio=0.1, test_ratio=0.3, seed=42):
        if round(train_ratio + val_ratio + test_ratio, 10) != 1.0:
            raise ValueError("train_ratio, val_ratio, and test_ratio must add up to 1.0")

        source_dir = os.path.join(self.data, category_name)
        if not os.path.isdir(source_dir):
            raise FileNotFoundError(f"Source category folder not found: {source_dir}")

        split_paths = self.separate_data()
        destination_paths = {
            split_name: os.path.join(split_root, category_name)
            for split_name, split_root in split_paths.items()
        }

        for destination_path in destination_paths.values():
            os.makedirs(destination_path, exist_ok=True)

        files = [
            file_name
            for file_name in os.listdir(source_dir)
            if os.path.isfile(os.path.join(source_dir, file_name))
        ]

        if not files:
            return {"train": 0, "val": 0, "test": 0}

        rng = random.Random(seed)
        rng.shuffle(files)

        total_files = len(files)
        train_count = int(total_files * train_ratio)
        val_count = int(total_files * val_ratio)

        train_files = files[:train_count]
        val_files = files[train_count:train_count + val_count]
        test_files = files[train_count + val_count:]

        split_file_map = {
            "train": train_files,
            "val": val_files,
            "test": test_files,
        }

        for split_name, file_names in split_file_map.items():
            destination_dir = destination_paths[split_name]
            for file_name in file_names:
                source_file = os.path.join(source_dir, file_name)
                destination_file = os.path.join(destination_dir, file_name)
                shutil.move(source_file, destination_file)

        return {
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        }