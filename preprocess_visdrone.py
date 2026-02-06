import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def letterbox(image, new_size=640, color=(114, 114, 114)):
    h, w = image.shape[:2]
    scale = min(new_size / h, new_size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (new_size - nh) // 2
    bottom = new_size - nh - top
    left = (new_size - nw) // 2
    right = new_size - nw - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


def augment(image):
    # Random horizontal flip
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        flipped = True
    else:
        flipped = False

    # Random brightness/contrast
    alpha = random.uniform(0.8, 1.2)
    beta = random.uniform(-10, 10)
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return image, flipped


def transform_boxes(boxes, scale, pad_x, pad_y, img_w, flipped, out_size):
    transformed = []
    for x, y, w, h, score, category, trunc, occ in boxes:
        if flipped:
            x = img_w - x - w
        x = x * scale + pad_x
        y = y * scale + pad_y
        w = w * scale
        h = h * scale
        x = max(0.0, min(out_size - 1, x))
        y = max(0.0, min(out_size - 1, y))
        w = max(1.0, min(out_size - x, w))
        h = max(1.0, min(out_size - y, h))
        transformed.append([x, y, w, h, score, category, trunc, occ])
    return transformed


def read_annotation(path: Path):
    boxes = []
    if not path.exists():
        return boxes
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            x, y, w, h, score, category, trunc, occ = parts[:8]
            boxes.append([float(x), float(y), float(w), float(h), score, category, trunc, occ])
    return boxes


def write_annotation(path: Path, boxes):
    with open(path, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write(",".join([
                f"{b[0]:.2f}", f"{b[1]:.2f}", f"{b[2]:.2f}", f"{b[3]:.2f}",
                str(b[4]), str(b[5]), str(b[6]), str(b[7])
            ]) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Preprocess VisDrone: split, augment, resize, and adjust boxes.")
    parser.add_argument("--data-root", default="VisDrone2019-DET-train/VisDrone2019-DET-train", help="Dataset root containing images/ and annotations/.")
    parser.add_argument("--out", default="preprocessing_outputs/preprocessed", help="Output root for preprocessed data.")
    parser.add_argument("--imgsz", type=int, default=640, help="Output image size (square).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument("--split", nargs=3, type=float, default=[0.7, 0.15, 0.15], help="Train/val/test split ratios.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of images (0 = all).")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    images_dir = data_root / "images"
    annotations_dir = data_root / "annotations"

    if not images_dir.exists() or not annotations_dir.exists():
        raise RuntimeError("images/ or annotations/ folder not found. Check --data-root.")

    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if args.limit and args.limit > 0:
        image_paths = image_paths[: args.limit]

    random.seed(args.seed)
    random.shuffle(image_paths)

    n = len(image_paths)
    n_train = int(n * args.split[0])
    n_val = int(n * args.split[1])
    train_paths = image_paths[:n_train]
    val_paths = image_paths[n_train:n_train + n_val]
    test_paths = image_paths[n_train + n_val:]

    out_root = Path(args.out)
    for split in ["train", "val", "test"]:
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "annotations").mkdir(parents=True, exist_ok=True)

    def process_split(paths, split_name, do_aug):
        for img_path in paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            ann_path = annotations_dir / f"{img_path.stem}.txt"
            boxes = read_annotation(ann_path)

            if do_aug:
                img, flipped = augment(img)
            else:
                flipped = False

            resized, scale, pad_x, pad_y = letterbox(img, new_size=args.imgsz)
            new_boxes = transform_boxes(boxes, scale, pad_x, pad_y, w, flipped, args.imgsz)

            out_img = out_root / split_name / "images" / img_path.name
            out_ann = out_root / split_name / "annotations" / f"{img_path.stem}.txt"
            cv2.imwrite(str(out_img), resized)
            write_annotation(out_ann, new_boxes)

    process_split(train_paths, "train", do_aug=True)
    process_split(val_paths, "val", do_aug=False)
    process_split(test_paths, "test", do_aug=False)

    # Save split lists
    def save_list(paths, split_name):
        list_path = out_root / f"{split_name}.txt"
        with open(list_path, "w", encoding="utf-8") as f:
            for p in paths:
                f.write(p.name + "\n")

    save_list(train_paths, "train")
    save_list(val_paths, "val")
    save_list(test_paths, "test")


if __name__ == "__main__":
    main()
