# Comparative-Analysis-of-Advanced-Object-Detection


---

# 🚀 Object Detection Inference (Images & Video)

This project performs **object detection inference only (no training)** using **pretrained YOLO models**, with additional **quantitative and qualitative evaluation on the VisDrone dataset**.

The repository is designed for **benchmarking, comparison, and deployment analysis** of detection and segmentation models on **aerial/drone imagery**.

---

## ⚙️ Setup

1. Create and activate a Python virtual environment (recommended)
2. Install dependencies:

```bash
pip install -r requirements.txt
```

Ensure you are using **Python 3.8+**.

---

## 🖼️ Image Inference

Run object detection on a **single image** or an **entire directory** of images.

```bash
python detect_images.py --source path/to/image_or_folder
```

### Output

* Annotated images are saved to:

```
outputs/images/
```

---

## 🎥 Video Inference

Run object detection on a video file:

```bash
python detect_video.py --source path/to/video.mp4
```

### Output

* Processed video is saved as:

```
outputs/video.mp4
```

### Live Preview (Optional)

```bash
python detect_video.py --source video.mp4 --show
```

* Press **`q`** to stop live inference.

---

## 🔧 Model Configuration

* Default model: **YOLOv8n** (lightweight & fast)
* You can switch models using:

```bash
--model yolov8s.pt
```

Supported models include:

* YOLOv8n / YOLOv8s
* YOLOv5nu / YOLOv5su
* RT-DETR-L
* Faster R-CNN
* SSD Lite
* YOLOv8n-seg
* Mask R-CNN

---

## 📊 VisDrone Dataset Evaluation

This project includes **both quantitative and qualitative evaluation** on the **VisDrone2019 dataset**, using a unified preprocessing and evaluation pipeline.

### Dataset Structure

The VisDrone dataset root should follow this structure:

```
VisDrone/
├── images/
└── annotations/
```

---

## 🖼️ Qualitative Evaluation (Visual Results)

Generate annotated samples to visually compare model predictions:

```bash
python visdrone_qualitative.py
```

### Output

```
preprocessing_outputs/<model_name>/qualitative/
```

Each folder contains:

* Bounding boxes
* Class labels
* Confidence scores

All qualitative comparisons use **the same frame indices** across models for fair visual analysis.

---

## 📈 Quantitative Evaluation (IoU = 0.5)

Run full detection metrics evaluation:

```bash
python visdrone_eval.py
```

### Metrics Computed

* Precision
* Recall
* AP@0.5
* mAP@0.5
* Per-class AP (cars, trucks, pedestrians)
* Inference time per image

### COCO → VisDrone Class Mapping

For models pretrained on COCO, enable class remapping:

```bash
python visdrone_eval.py --coco-map
```

---

## 🧠 Segmentation Evaluation

Segmentation models are evaluated using **qualitative mask comparison**:

* `YOLOv8n-seg` – fast, real-time segmentation
* `Mask R-CNN` – high-quality but slow segmentation

Scripts:

```bash
python seg_qualitative.py
python maskrcnn_seg_qualitative.py
```

Outputs are saved to:

```
preprocessing_outputs/yolov8n_seg/
preprocessing_outputs/maskrcnn_seg/
```

---

## 📁 Output Organization

All generated results are stored under:

```
preprocessing_outputs/
```

Including:

* Per-model inference results
* Annotated qualitative images
* Detection comparison summaries
* Segmentation comparisons
* Preprocessed train/val/test splits

This structure makes the evaluation **fully reproducible**.

---

## 📝 Notes

* All models are **pretrained (no fine-tuning)**
* Performance reflects **COCO → VisDrone domain gap**
* Results highlight **architecture trade-offs**:

  * Speed vs accuracy
  * Real-time vs offline analysis
* CPU inference was used; GPU will significantly improve speed

---

## 📌 Use Cases

✔ Real-time drone surveillance
✔ Offline aerial video analysis
✔ Model benchmarking
✔ Academic projects & hackathons
✔ Deployment feasibility studies

-
