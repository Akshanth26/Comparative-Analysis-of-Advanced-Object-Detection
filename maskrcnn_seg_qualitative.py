import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn

COCO_INSTANCE_CATEGORY_NAMES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog",
    "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


def main():
    parser = argparse.ArgumentParser(description="Segmentation inference using Mask R-CNN (COCO pretrained).")
    parser.add_argument("--data-root", default="VisDrone2019-DET-train/VisDrone2019-DET-train", help="Dataset root containing images/.")
    parser.add_argument("--out", default="outputs/visdrone_seg_samples_maskrcnn", help="Output directory.")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold.")
    parser.add_argument("--limit", type=int, default=15, help="Number of images to sample.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    images_dir = data_root / "images"
    if not images_dir.exists():
        raise RuntimeError("images/ folder not found. Check --data-root.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    image_paths = image_paths[: args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = maskrcnn_resnet50_fpn(weights="DEFAULT").to(device)
    model.eval()
    transform = transforms.Compose([transforms.ToTensor()])

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor = transform(img_rgb).to(device)

        with torch.no_grad():
            outputs = model([tensor])[0]

        boxes = outputs.get("boxes", [])
        scores = outputs.get("scores", [])
        labels = outputs.get("labels", [])
        masks = outputs.get("masks", [])

        overlay = img_bgr.copy()
        for i in range(len(scores)):
            score = float(scores[i])
            if score < args.conf:
                continue
            x1, y1, x2, y2 = [int(v) for v in boxes[i].tolist()]
            cls_idx = int(labels[i])
            cls_name = COCO_INSTANCE_CATEGORY_NAMES[cls_idx] if cls_idx < len(COCO_INSTANCE_CATEGORY_NAMES) else "cls"

            if len(masks) > i:
                mask = masks[i, 0].detach().cpu().numpy()
                mask = (mask > 0.5).astype(np.uint8)
                color = (0, 255, 0)
                overlay[mask == 1] = (0.6 * overlay[mask == 1] + 0.4 * np.array(color)).astype(np.uint8)

            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(overlay, f"{cls_name} {score:.2f}", (x1, max(0, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), overlay)


if __name__ == "__main__":
    main()
