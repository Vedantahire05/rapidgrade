import os
import pandas as pd
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

# Optional: automatically try variations if needed
AUTO_FILENAME_FIX = True

def resolve_filename(split, filetype):
    """
    Return the correct file path for given split and file type.
    filetype: 'images' or 'labels' (plural!)
    """
    # Try standard plural filenames
    path = os.path.join(RAW_DATA_DIR, "file", f"{split}_{filetype}.txt")
    if os.path.exists(path):
        return path
    
    # Try singular (for backward compatibility)
    if AUTO_FILENAME_FIX:
        path = os.path.join(RAW_DATA_DIR, "file", f"{split}_{filetype[:-1]}.txt")
        if os.path.exists(path):
            return path
    
    raise FileNotFoundError(f"{filetype} file not found for split '{split}'")

def generate_csv(split):
    """
    Generate CSV for a given split: train / val / test
    """
    images_txt = resolve_filename(split, "images")
    labels_txt = resolve_filename(split, "labels")  # plural now

    print(f"[DEBUG] Using images file: {images_txt}")
    print(f"[DEBUG] Using labels file: {labels_txt}")

    # Read image names
    with open(images_txt, "r") as f:
        image_names = [line.strip() for line in f.readlines()]

    # Read labels
    with open(labels_txt, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines()]

    if len(image_names) != len(labels):
        raise ValueError(f"Mismatch in {split} images and labels count: "
                         f"{len(image_names)} vs {len(labels)}")

    # Map image names to full paths in word_level_images
    # Map image names to full paths
    image_paths = []
    for name in image_names:
        # If the name already starts with 'word_level_images', join with RAW_DATA_DIR only
        if name.startswith("word_level_images"):
            path = os.path.join(RAW_DATA_DIR, name)
        else:
            path = os.path.join(RAW_DATA_DIR, "word_level_images", name)
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")
        
        image_paths.append(path)


    # Create DataFrame
    df = pd.DataFrame({"image_path": image_paths, "label": labels})

    # Save CSV
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(PROCESSED_DATA_DIR, f"{split}.csv")
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved {split} CSV to {csv_path}")

    # Optional: preview first 5 rows
    print(f"[INFO] Preview of {split}.csv:")
    print(df.head())

if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        generate_csv(split)
