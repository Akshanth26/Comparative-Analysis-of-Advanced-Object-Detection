import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Qualitative inference on VisDrone images.")
    parser.add_argument("--data-root", default="VisDrone2019-DET-train/VisDrone2019-DET-train", help="Dataset root containing images/.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path or name.")
    parser.add_argument("--out", default="outputs/visdrone_samples", help="Output directory.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--limit", type=int, default=20, help="Number of images to sample.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    images_dir = data_root / "images"
    if not images_dir.exists():
        raise RuntimeError("images/ folder not found. Check --data-root.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    image_paths = image_paths[: args.limit]

    model = YOLO(args.model)

    for img_path in image_paths:
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            imgsz=args.imgsz,
            save=False,
            verbose=False,
        )
        annotated = results[0].plot()
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), annotated)


if __name__ == "__main__":
    main()
