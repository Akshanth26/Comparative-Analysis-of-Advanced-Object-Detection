import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    fasterrcnn_mobilenet_v3_large_fpn,
)

VISDRONE_CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}

COCO_TO_VISDRONE = {
    1: 1,   # person -> pedestrian
    2: 3,   # bicycle -> bicycle
    3: 4,   # car -> car
    4: 10,  # motorcycle -> motor
    6: 9,   # bus -> bus
    8: 6,   # truck -> truck
}


def load_model(name: str):
    if name == "ssdlite320":
        model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    elif name == "fasterrcnn_mobilenet":
        model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT")
    else:
        raise ValueError("Unsupported model. Use ssdlite320 or fasterrcnn_mobilenet.")
    model.eval()
    return model


def load_visdrone_gt(annotation_path: Path):
    boxes = []
    if not annotation_path.exists():
        return boxes
    with open(annotation_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            x, y, w, h, score, category, trunc, occ = parts[:8]
            category = int(category)
            if category <= 0:
                continue
            x, y, w, h = float(x), float(y), float(w), float(h)
            boxes.append([x, y, x + w, y + h, category])
    return boxes


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def compute_ap(recalls, precisions):
    if len(recalls) == 0:
        return 0.0
    recalls = np.array(recalls)
    precisions = np.array(precisions)
    order = np.argsort(recalls)
    recalls = recalls[order]
    precisions = precisions[order]
    precisions = np.maximum.accumulate(precisions[::-1])[::-1]
    ap = 0.0
    for i in range(1, len(recalls)):
        ap += (recalls[i] - recalls[i - 1]) * precisions[i]
    return float(ap)


def main():
    parser = argparse.ArgumentParser(description="Quantitative evaluation using torchvision models (IoU=0.5).")
    parser.add_argument("--data-root", default="VisDrone2019-DET-train/VisDrone2019-DET-train", help="Dataset root containing images/ and annotations/.")
    parser.add_argument("--model", default="ssdlite320", help="Model: ssdlite320 or fasterrcnn_mobilenet")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for TP/FP.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of images for quick evaluation.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    images_dir = data_root / "images"
    annotations_dir = data_root / "annotations"

    if not images_dir.exists() or not annotations_dir.exists():
        raise RuntimeError("images/ or annotations/ folder not found. Check --data-root.")

    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if args.limit and args.limit > 0:
        image_paths = image_paths[: args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model).to(device)
    transform = transforms.Compose([transforms.ToTensor()])

    gt_by_class = {cid: 0 for cid in VISDRONE_CLASSES}
    detections_by_class = {cid: [] for cid in VISDRONE_CLASSES}

    total_time = 0.0

    for img_path in image_paths:
        ann_path = annotations_dir / f"{img_path.stem}.txt"
        gt_boxes = load_visdrone_gt(ann_path)

        gt_per_class = {cid: [] for cid in VISDRONE_CLASSES}
        for x1, y1, x2, y2, cid in gt_boxes:
            if cid in gt_per_class:
                gt_per_class[cid].append([x1, y1, x2, y2])
                gt_by_class[cid] += 1

        img = transform(torchvision_read(img_path)).to(device)

        start = time.time()
        with torch.no_grad():
            outputs = model([img])[0]
        total_time += time.time() - start

        boxes = outputs.get("boxes", [])
        scores = outputs.get("scores", [])
        labels = outputs.get("labels", [])

        used = {cid: [False] * len(gt_per_class[cid]) for cid in gt_per_class}

        for box, score, label in zip(boxes, scores, labels):
            if float(score) < args.conf:
                continue
            coco_cls = int(label)
            if coco_cls not in COCO_TO_VISDRONE:
                continue
            cls = COCO_TO_VISDRONE[coco_cls]

            xyxy = box.tolist()

            best_iou = 0.0
            best_j = -1
            for j, gt_box in enumerate(gt_per_class[cls]):
                if used[cls][j]:
                    continue
                iou_val = iou(xyxy, gt_box)
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_j = j

            tp = 0
            fp = 1
            if best_iou >= args.iou and best_j >= 0:
                tp = 1
                fp = 0
                used[cls][best_j] = True

            detections_by_class[cls].append((float(score), tp, fp))

    results_table = []
    ap_list = []
    for cid, detections in detections_by_class.items():
        detections.sort(key=lambda x: x[0], reverse=True)
        tps = np.array([d[1] for d in detections], dtype=float)
        fps = np.array([d[2] for d in detections], dtype=float)
        if len(tps) == 0:
            precision = 0.0
            recall = 0.0
            ap = 0.0
        else:
            cum_tps = np.cumsum(tps)
            cum_fps = np.cumsum(fps)
            precision_curve = cum_tps / np.maximum(cum_tps + cum_fps, 1e-9)
            recall_curve = cum_tps / max(gt_by_class[cid], 1)
            precision = float(precision_curve[-1])
            recall = float(recall_curve[-1])
            ap = compute_ap(recall_curve, precision_curve)

        if gt_by_class[cid] > 0:
            ap_list.append(ap)

        results_table.append((cid, VISDRONE_CLASSES[cid], gt_by_class[cid], precision, recall, ap))

    mean_ap = float(np.mean(ap_list)) if ap_list else 0.0
    avg_time = total_time / max(len(image_paths), 1)

    print("Class | Name | GT | Precision | Recall | AP50")
    for cid, name, gt, prec, rec, ap in results_table:
        print(f"{cid:>2} | {name:<16} | {gt:>5} | {prec:>9.3f} | {rec:>6.3f} | {ap:>5.3f}")

    print(f"\nOverall mAP50: {mean_ap:.3f}")
    print(f"Avg inference time per image: {avg_time*1000:.2f} ms")


def torchvision_read(path: Path):
    import cv2
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


if __name__ == "__main__":
    main()
