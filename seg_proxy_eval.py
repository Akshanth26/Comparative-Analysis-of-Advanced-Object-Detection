import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn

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


def rect_mask(box, shape):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1 = max(0, min(shape[1] - 1, x1))
    x2 = max(0, min(shape[1], x2))
    y1 = max(0, min(shape[0] - 1, y1))
    y2 = max(0, min(shape[0], y2))
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    return mask


def mask_iou(mask_a, mask_b):
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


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


def predict_yolo(model, img_path, conf, imgsz, image_shape):
    results = model.predict(
        source=str(img_path),
        conf=conf,
        imgsz=imgsz,
        save=False,
        verbose=False,
    )
    result = results[0]
    masks = result.masks
    boxes = result.boxes
    if masks is None or boxes is None:
        return []
    data = masks.data.cpu().numpy()  # (N, H, W)
    preds = []
    for i in range(len(data)):
        score = float(boxes.conf[i])
        cls = int(boxes.cls[i])
        if cls not in COCO_TO_VISDRONE:
            continue
        vis_cls = COCO_TO_VISDRONE[cls]
        mask = (data[i] > 0.5).astype(np.uint8)
        if mask.shape != image_shape:
            mask = cv2.resize(mask, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_NEAREST)
        preds.append((score, vis_cls, mask))
    return preds


def predict_maskrcnn(model, img_path, conf, device):
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return []
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = transforms.ToTensor()(img_rgb).to(device)
    with torch.no_grad():
        outputs = model([tensor])[0]
    masks = outputs.get("masks", [])
    scores = outputs.get("scores", [])
    labels = outputs.get("labels", [])
    preds = []
    for i in range(len(scores)):
        score = float(scores[i])
        if score < conf:
            continue
        coco_cls = int(labels[i])
        if coco_cls not in COCO_TO_VISDRONE:
            continue
        vis_cls = COCO_TO_VISDRONE[coco_cls]
        mask = masks[i, 0].detach().cpu().numpy()
        mask = (mask > 0.5).astype(np.uint8)
        preds.append((score, vis_cls, mask))
    return preds


def main():
    parser = argparse.ArgumentParser(description="Proxy segmentation evaluation using GT boxes as masks.")
    parser.add_argument("--data-root", default="VisDrone2019-DET-train/VisDrone2019-DET-train", help="Dataset root containing images/ and annotations/.")
    parser.add_argument("--backend", choices=["yolo", "maskrcnn"], required=True, help="Segmentation backend.")
    parser.add_argument("--model", required=True, help="Model path/name (YOLO) or 'maskrcnn' for Mask R-CNN.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (YOLO only).")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for TP/FP.")
    parser.add_argument("--limit", type=int, default=15, help="Limit number of images.")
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

    if args.backend == "yolo":
        yolo_model = YOLO(args.model)
    else:
        yolo_model = None
        mask_model = maskrcnn_resnet50_fpn(weights="DEFAULT").to(device)
        mask_model.eval()

    gt_by_class = {cid: 0 for cid in VISDRONE_CLASSES}
    detections_by_class = {cid: [] for cid in VISDRONE_CLASSES}

    total_time = 0.0

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]

        ann_path = annotations_dir / f"{img_path.stem}.txt"
        gt_boxes = load_visdrone_gt(ann_path)

        gt_per_class = {cid: [] for cid in VISDRONE_CLASSES}
        for x1, y1, x2, y2, cid in gt_boxes:
            if cid in gt_per_class:
                gt_per_class[cid].append(rect_mask([x1, y1, x2, y2], (h, w)))
                gt_by_class[cid] += 1

        start = time.time()
        if args.backend == "yolo":
            preds = predict_yolo(yolo_model, img_path, args.conf, args.imgsz, (h, w))
        else:
            preds = predict_maskrcnn(mask_model, img_path, args.conf, device)
        total_time += time.time() - start

        used = {cid: [False] * len(gt_per_class[cid]) for cid in gt_per_class}

        for score, cls, pred_mask in preds:
            best_iou = 0.0
            best_j = -1
            for j, gt_mask in enumerate(gt_per_class[cls]):
                if used[cls][j]:
                    continue
                iou_val = mask_iou(pred_mask, gt_mask)
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_j = j

            tp = 0
            fp = 1
            if best_iou >= args.iou and best_j >= 0:
                tp = 1
                fp = 0
                used[cls][best_j] = True

            detections_by_class[cls].append((score, tp, fp))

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

    print("Proxy segmentation eval (GT boxes as masks)")
    print("Class | Name | GT | Precision | Recall | AP50")
    for cid, name, gt, prec, rec, ap in results_table:
        print(f"{cid:>2} | {name:<16} | {gt:>5} | {prec:>9.3f} | {rec:>6.3f} | {ap:>5.3f}")

    print(f"\nOverall proxy mAP50: {mean_ap:.3f}")
    print(f"Avg inference time per image: {avg_time*1000:.2f} ms")


if __name__ == "__main__":
    main()
