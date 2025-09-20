# src/ocr/dataset.py
import os
import pandas as pd
import unicodedata
import numpy as np
import json
from collections import Counter
from tqdm import tqdm
import time
import argparse
from sklearn.model_selection import train_test_split
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


AUTO_FILENAME_FIX = True

def log_step(msg):
    """Logging with timestamp"""
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}")

def normalize_label(text):
    """Fast text normalization"""
    text = str(text).strip()
    # Normalize Unicode (handles accents, special chars)
    text = unicodedata.normalize("NFKC", text)
    # Remove excessive whitespace but preserve single spaces
    text = " ".join(text.split())
    # Optional: uncomment next line for lowercase only
    # text = text.lower()
    return text

def resolve_filename(split, filetype):
    """Resolve filename with automatic fixing"""
    path = os.path.join(RAW_DATA_DIR, "file", f"{split}_{filetype}.txt")
    if os.path.exists(path):
        return path
    if AUTO_FILENAME_FIX:
        # Try singular form
        path = os.path.join(RAW_DATA_DIR, "file", f"{split}_{filetype[:-1]}.txt")
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{filetype} file not found for split '{split}'")

def read_files(images_file, labels_file):
    """Read image and label files with progress tracking"""
    log_step(f"Reading images from: {images_file}")
    
    with open(images_file, "r") as f:
        image_names = [line.strip() for line in tqdm(f.readlines(), desc="Loading image names") if line.strip()]
    
    log_step(f"Reading labels from: {labels_file}")
    with open(labels_file, "r", encoding="utf-8") as f:
        labels = [normalize_label(line.strip()) for line in tqdm(f.readlines(), desc="Loading & normalizing labels")]
    
    if len(image_names) != len(labels):
        raise ValueError(f"Image/label count mismatch: {len(image_names)} vs {len(labels)}")
    
    log_step(f"Successfully read {len(image_names)} image-label pairs")
    return image_names, labels

def map_image_paths(image_names):
    """Map image names to full paths - NO file existence checking for speed"""
    log_step("Mapping image paths...")
    image_paths = []
    
    for name in tqdm(image_names, desc="Mapping paths"):
        if name.startswith("word_level_images"):
            path = os.path.join(RAW_DATA_DIR, name)
        else:
            path = os.path.join(RAW_DATA_DIR, "word_level_images", name)
        image_paths.append(path)
    
    return image_paths

def fast_validate_labels(labels):
    """Lightning-fast text-only validation"""
    log_step("Running fast label validation...")
    
    valid_mask = []
    stats = {
        'empty': 0,
        'too_long': 0,
        'no_alphanumeric': 0,
        'too_many_special': 0,
        'valid': 0
    }
    
    for label in tqdm(labels, desc="Validating labels"):
        label_str = str(label).strip()
        is_valid = True
        
        # Check empty
        if not label_str:
            stats['empty'] += 1
            is_valid = False
        
        # Check length
        elif len(label_str) > 100:  # Very long labels are suspicious
            stats['too_long'] += 1
            is_valid = False
            
        # Check has alphanumeric
        elif not any(c.isalnum() for c in label_str):
            stats['no_alphanumeric'] += 1
            is_valid = False
            
        # Check special character ratio
        elif len(label_str) > 1:  # Only check for multi-char labels
            special_count = sum(1 for c in label_str if not c.isalnum() and c != ' ')
            if special_count > len(label_str) * 0.6:  # More than 60% special chars
                stats['too_many_special'] += 1
                is_valid = False
        
        if is_valid:
            stats['valid'] += 1
            
        valid_mask.append(is_valid)
    
    # Print validation stats
    total = len(labels)
    log_step("Label validation results:")
    for issue, count in stats.items():
        percentage = (count / total) * 100
        print(f"  {issue}: {count:,} ({percentage:.2f}%)")
    
    return valid_mask

def analyze_dataset_fast(labels):
    """Fast dataset analysis without image processing"""
    log_step("Analyzing dataset statistics...")
    
    # Convert to strings for analysis
    labels_str = [str(label) for label in labels]
    
    # Label length statistics
    label_lengths = [len(label) for label in labels_str]
    
    print(f"\n=== Dataset Statistics ===")
    print(f"Total samples: {len(labels):,}")
    print(f"Label length stats:")
    print(f"  Mean: {np.mean(label_lengths):.2f}")
    print(f"  Median: {np.median(label_lengths):.1f}")
    print(f"  Min: {np.min(label_lengths)}")
    print(f"  Max: {np.max(label_lengths)}")
    print(f"  95th percentile: {np.percentile(label_lengths, 95):.1f}")
    
    # Character analysis
    log_step("Analyzing character distribution...")
    all_text = ''.join(labels_str)
    char_counts = Counter(all_text)
    unique_chars = set(all_text)
    
    print(f"\nCharacter statistics:")
    print(f"  Unique characters: {len(unique_chars)}")
    print(f"  Total characters: {len(all_text):,}")
    print(f"  Most common: {dict(char_counts.most_common(10))}")
    
    # Show character set preview
    printable_chars = sorted([c for c in unique_chars if c.isprintable() and c != ' '])
    print(f"  Character set preview: {''.join(printable_chars[:100])}{'...' if len(printable_chars) > 100 else ''}")
    
    return {
        'total_samples': len(labels),
        'unique_chars': len(unique_chars),
        'mean_length': np.mean(label_lengths),
        'max_length': np.max(label_lengths),
        'char_counts': char_counts
    }

def create_charset_mapping(all_labels, min_char_freq=2):
    """Create character to index mapping with frequency filtering"""
    log_step("Creating character set mapping...")
    
    # Count all characters
    all_text = ''.join([str(label) for label in all_labels])
    char_counts = Counter(all_text)
    
    # Filter by frequency
    if min_char_freq > 1:
        filtered_chars = {char for char, count in char_counts.items() 
                         if count >= min_char_freq}
        log_step(f"Filtered characters by frequency (min={min_char_freq}): "
                f"{len(char_counts)} -> {len(filtered_chars)}")
    else:
        filtered_chars = set(char_counts.keys())
    
    # Create mapping
    char2idx = {'<BLANK>': 0}  # CTC blank token
    
    # Add unknown token
    char2idx['<UNK>'] = 1
    
    # Add regular characters (sorted for consistency)
    regular_chars = sorted([char for char in filtered_chars if char not in char2idx])
    
    for i, char in enumerate(regular_chars, len(char2idx)):
        char2idx[char] = i
    
    log_step(f"Created charset with {len(char2idx)} characters")
    
    # Show some examples
    sample_chars = regular_chars[:50] if len(regular_chars) > 50 else regular_chars
    print(f"Sample characters: {''.join(sample_chars)}")
    
    return char2idx

def fast_generate_csv(split, enable_basic_filtering=True):
    """Fast CSV generation with minimal overhead"""
    log_step(f"\n=== Processing {split.upper()} Split ===")
    
    try:
        images_file = resolve_filename(split, "images")
        labels_file = resolve_filename(split, "labels")
    except FileNotFoundError as e:
        log_step(f"ERROR: {e}")
        return None
    
    # Read files
    image_names, labels = read_files(images_file, labels_file)
    
    # Map paths (fast - no file checking)
    image_paths = map_image_paths(image_names)
    
    # Create initial DataFrame
    df = pd.DataFrame({
        "image_path": image_paths, 
        "label": labels
    })
    
    initial_count = len(df)
    log_step(f"Initial dataset size: {initial_count:,} samples")
    
    # Fast analysis
    stats = analyze_dataset_fast(labels)
    
    # Optional basic filtering (text-only, very fast)
    if enable_basic_filtering:
        log_step("Applying basic filtering...")
        
        # Get validation mask
        valid_mask = fast_validate_labels(labels)
        
        # Apply filter
        df_filtered = df[valid_mask].reset_index(drop=True)
        final_count = len(df_filtered)
        
        log_step(f"Filtered dataset: {initial_count:,} -> {final_count:,} samples "
                f"(removed {initial_count - final_count:,} samples)")
        
        df = df_filtered
    else:
        log_step("Skipping filtering (keeping all samples)")
    
    # Save CSV
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(PROCESSED_DATA_DIR, f"{split}.csv")
    
    log_step(f"Saving CSV to: {csv_path}")
    df.to_csv(csv_path, index=False)
    
    log_step(f"✅ Successfully saved {len(df):,} samples")
    
    # Show sample data
    print(f"\nSample data from {split}:")
    print(df.head(3)[['label']].to_string())
    
    # Save quick stats (fix JSON serialization)
    stats_path = os.path.join(PROCESSED_DATA_DIR, f"{split}_stats.json")
    quick_stats = {
        'split': split,
        'initial_samples': int(initial_count),
        'final_samples': int(len(df)),
        'filtered': bool(enable_basic_filtering),
        'mean_label_length': float(stats['mean_length']),
        'max_label_length': int(stats['max_length']),
        'unique_characters': int(stats['unique_chars'])
    }
    
    with open(stats_path, 'w') as f:
        json.dump(quick_stats, f, indent=2)
    
    return df

def create_charset_from_all_splits():
    """Create charset mapping from all processed splits"""
    log_step("\n=== Creating Character Set Mapping ===")
    
    all_labels = []
    splits_processed = []
    
    for split in ["train", "val", "test"]:
        csv_path = os.path.join(PROCESSED_DATA_DIR, f"{split}.csv")
        if os.path.exists(csv_path):
            log_step(f"Loading labels from {split}...")
            df = pd.read_csv(csv_path)
            split_labels = df['label'].astype(str).tolist()
            all_labels.extend(split_labels)
            splits_processed.append(split)
            log_step(f"Added {len(split_labels):,} labels from {split}")
        else:
            log_step(f"WARNING: {split}.csv not found, skipping...")
    
    if not all_labels:
        raise ValueError("No labels found! Make sure CSV files exist.")
    
    log_step(f"Total labels for charset creation: {len(all_labels):,}")
    
    # Create character mapping
    char2idx = create_charset_mapping(all_labels, min_char_freq=2)
    
    # Save charset
    charset_path = os.path.join(PROCESSED_DATA_DIR, "char2idx.json")
    log_step(f"Saving character mapping to: {charset_path}")
    
    with open(charset_path, "w", encoding="utf-8") as f:
        json.dump(char2idx, f, indent=2, ensure_ascii=False)
    
    log_step(f"✅ Character mapping saved with {len(char2idx)} characters")
    
    return char2idx


# -------------------------------
# DEFINITIVE 3-WAY SPLIT FUNCTION
# -------------------------------
def resplit_data(val_size=0.02, test_size=0.02, random_state=42):
    """
    Loads train.csv, val.csv, and test.csv, merges them, shuffles, and creates
    a new, correctly randomized train/validation/test split.
    """
    log_step("\n=== Automatically Performing 3-Way Re-split ===")
    
    # Paths to the original, flawed split files
    train_csv_path = os.path.join(PROCESSED_DATA_DIR, "train.csv")
    val_csv_path = os.path.join(PROCESSED_DATA_DIR, "val.csv")
    test_csv_path = os.path.join(PROCESSED_DATA_DIR, "test.csv")

    # Load all available data
    all_dfs = []
    if os.path.exists(train_csv_path):
        log_step(f"Loading original training set...")
        all_dfs.append(pd.read_csv(train_csv_path))
    if os.path.exists(val_csv_path):
        log_step(f"Loading original validation set...")
        all_dfs.append(pd.read_csv(val_csv_path))
    if os.path.exists(test_csv_path):
        log_step(f"Loading original test set...")
        all_dfs.append(pd.read_csv(test_csv_path))

    if not all_dfs:
        log_step("ERROR: No train, val, or test CSV files found to merge.")
        return

    log_step("Merging all datasets into a single master set...")
    master_df = pd.concat(all_dfs, ignore_index=True)
    master_df.dropna(subset=['label'], inplace=True)
    master_df = master_df.drop_duplicates().reset_index(drop=True)
    
    log_step(f"Total unique samples in master set: {len(master_df):,}")
    log_step("Shuffling and performing 3-way split...")
    
    # First split: separate out the final test set
    train_val_df, test_final_df = train_test_split(
        master_df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True
    )
    
    # Second split: create training and validation sets from the remaining data
    train_final_df, val_final_df = train_test_split(
        train_val_df,
        test_size=val_size / (1 - test_size), # Adjust val_size for the reduced dataset
        random_state=random_state,
        shuffle=True
    )

    # Define new output paths
    train_final_path = os.path.join(PROCESSED_DATA_DIR, "train_final.csv")
    val_final_path = os.path.join(PROCESSED_DATA_DIR, "val_final.csv")
    test_final_path = os.path.join(PROCESSED_DATA_DIR, "test_final.csv")

    # Save the new, correctly split files
    log_step(f"Saving FINAL training set to: {train_final_path} ({len(train_final_df):,} samples)")
    train_final_df.to_csv(train_final_path, index=False)
    
    log_step(f"Saving FINAL validation set to: {val_final_path} ({len(val_final_df):,} samples)")
    val_final_df.to_csv(val_final_path, index=False)
    
    log_step(f"Saving FINAL test set to: {test_final_path} ({len(test_final_df):,} samples)")
    test_final_df.to_csv(test_final_path, index=False)
    
    log_step("✅ Definitive 3-way split complete!")

def main(args):
    """Main function - fast processing pipeline"""

    # --- ADDED: Handle re-splitting ---
    if args.resplit:
        resplit_data()
        return
    # ------------------------------------

    start_time = time.time()
    
    print("=" * 60)
    print("🚀 FAST OCR Dataset Processing Pipeline")
    print("=" * 60)
    
    # Process each split
    processed_splits = []
    
    for split in ["train", "val", "test"]:
        log_step(f"\n📁 Processing {split} split...")
        
        try:
            df = fast_generate_csv(
                split, 
                enable_basic_filtering=True  # Fast text-only filtering
            )
            
            if df is not None:
                processed_splits.append(split)
                log_step(f"✅ {split} processed successfully")
            else:
                log_step(f"⚠️  {split} skipped (files not found)")
                
        except Exception as e:
            log_step(f"❌ Error processing {split}: {e}")
            continue
    
    # Create character set if we processed any splits
    if processed_splits:
        try:
            log_step(f"\n📚 Creating character set from {len(processed_splits)} splits...")
            char2idx = create_charset_from_all_splits()
            log_step("✅ Character set created successfully")
            
        except Exception as e:
            log_step(f"❌ Error creating character set: {e}")
    
    # Final summary
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("🎉 PROCESSING COMPLETE!")
    print("=" * 60)
    
    log_step(f"Total processing time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    
    # Summary statistics
    total_samples = 0
    for split in processed_splits:
        csv_path = os.path.join(PROCESSED_DATA_DIR, f"{split}.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            samples = len(df)
            total_samples += samples
            avg_len = df['label'].str.len().mean()
            max_len = df['label'].str.len().max()
            
            print(f"📊 {split.upper()}: {samples:,} samples | "
                  f"avg_length: {avg_len:.1f} | max_length: {max_len}")
    
    print(f"\n📈 Total samples across all splits: {total_samples:,}")
    
    # Check character set
    charset_path = os.path.join(PROCESSED_DATA_DIR, "char2idx.json")
    if os.path.exists(charset_path):
        with open(charset_path, 'r', encoding='utf-8') as f:
            char2idx = json.load(f)
        print(f"🔤 Character vocabulary size: {len(char2idx)}")
    
    print(f"\n✨ Ready for training! Next step: test your dataloader")
    print(f"   python -c \"from src.ocr.dataloader import *; print('Dataloader ready!')\"")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR Dataset Processing")
    parser.add_argument(
        '--resplit', 
        action='store_true', 
        help="Run the re-splitting utility instead of the main processing pipeline."
    )
    args = parser.parse_args()
    main(args)