import os
import csv
import random
import argparse
import shutil


def parse_args():
    parser = argparse.ArgumentParser(description="Wafer dataset split utility")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing wafer images")
    parser.add_argument("--label_csv", type=str, required=True, help="CSV file with columns: filename,label (0=normal,1=defect)")
    parser.add_argument("--output_dir", type=str, default="./data/split", help="Output directory for split dataset")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Training set ratio")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Validation set ratio")
    parser.add_argument("--test_ratio", type=float, default=0.15, help="Test set ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--copy_files", action="store_true", help="Copy image files instead of creating symlinks")
    return parser.parse_args()


def read_label_csv(csv_path):
    samples = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append({
                "filename": row["filename"],
                "label": int(row["label"]),
            })
    return samples


def split_samples(samples, train_ratio, val_ratio, seed):
    random.seed(seed)
    random.shuffle(samples)

    n = len(samples)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_samples = samples[:n_train]
    val_samples = samples[n_train : n_train + n_val]
    test_samples = samples[n_train + n_val :]

    return train_samples, val_samples, test_samples


def write_split_csv(samples, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label"])
        writer.writeheader()
        writer.writerows(samples)


def copy_or_link(src, dst, use_copy):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if use_copy:
        shutil.copy2(src, dst)
    else:
        if os.path.exists(dst):
            os.remove(dst)
        os.symlink(os.path.abspath(src), dst)


def organize_files(samples, image_dir, split_image_dir, use_copy):
    os.makedirs(split_image_dir, exist_ok=True)
    for sample in samples:
        src = os.path.join(image_dir, sample["filename"])
        dst = os.path.join(split_image_dir, sample["filename"])
        if os.path.exists(src):
            copy_or_link(src, dst, use_copy)


def main():
    args = parse_args()

    samples = read_label_csv(args.label_csv)
    print(f"Total samples: {len(samples)}")

    train_samples, val_samples, test_samples = split_samples(
        samples, args.train_ratio, args.val_ratio, args.seed
    )

    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")

    train_defect = sum(1 for s in train_samples if s["label"] == 1)
    val_defect = sum(1 for s in val_samples if s["label"] == 1)
    test_defect = sum(1 for s in test_samples if s["label"] == 1)
    print(f"Defect ratio - Train: {train_defect}/{len(train_samples)}, "
          f"Val: {val_defect}/{len(val_samples)}, "
          f"Test: {test_defect}/{len(test_samples)}")

    os.makedirs(args.output_dir, exist_ok=True)

    write_split_csv(train_samples, os.path.join(args.output_dir, "train.csv"))
    write_split_csv(val_samples, os.path.join(args.output_dir, "val.csv"))
    write_split_csv(test_samples, os.path.join(args.output_dir, "test.csv"))

    if args.copy_files and os.path.isdir(args.image_dir):
        organize_files(train_samples, args.image_dir,
                       os.path.join(args.output_dir, "train", "images"), True)
        organize_files(val_samples, args.image_dir,
                       os.path.join(args.output_dir, "val", "images"), True)
        organize_files(test_samples, args.image_dir,
                       os.path.join(args.output_dir, "test", "images"), True)

    print(f"Dataset split completed. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
