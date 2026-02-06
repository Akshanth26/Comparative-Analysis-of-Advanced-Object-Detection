import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(input_path: Path):
    if input_path.is_file():
        if input_path.suffix.lower() in SUPPORTED_EXTS:
            yield input_path
        return
    for ext in SUPPORTED_EXTS:
        yield from input_path.rglob(f"*{ext}")


def main():
    parser = argparse.ArgumentParser(description="Object detection inference on images.")
    parser.add_argument("--source", required=True, help="Image file or directory.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path or name.")
    parser.add_argument("--out", default="outputs/images", help="Output directory.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--save-txt", action="store_true", help="Save labels to text files.")
    args = parser.parse_args()

    source = Path(args.source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)

    for img_path in iter_images(source):
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            imgsz=args.imgsz,
            save=False,
            verbose=False,
        )
        result = results[0]
        annotated = result.plot()
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), annotated)

        if args.save_txt:
            txt_path = out_dir / f"{img_path.stem}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()
                    f.write(f"{cls} {conf:.4f} {xyxy[0]:.2f} {xyxy[1]:.2f} {xyxy[2]:.2f} {xyxy[3]:.2f}\n")


if __name__ == "__main__":
    main()
