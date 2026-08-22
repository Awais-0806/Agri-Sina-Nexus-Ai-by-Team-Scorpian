"""
Fine-tunes YOLOv8 as a crop-disease CLASSIFIER (not detector) on a
labeled leaf-image dataset.

WHY THIS FILE CAN'T RUN IN THE CHAT SANDBOX:
- Kaggle (where PlantVillage lives) isn't reachable from this sandbox's
  network whitelist.
- No GPU here — CPU training on a real dataset would take far too long.
Run this in Claude Code / your own machine (or a cloud GPU box) where
both of those are available.

SETUP (run these yourself first):
  1. Get a labeled dataset. Easiest starting point:
     PlantVillage (~54k images, 38 disease/healthy classes):
     https://www.kaggle.com/datasets/emmarex/plantdisease
     Download it, then arrange it like:

       data/
         train/
           Tomato___Early_blight/*.jpg
           Tomato___healthy/*.jpg
           Potato___Late_blight/*.jpg
           ...
         val/
           Tomato___Early_blight/*.jpg
           ...

     (Ultralytics auto-detects this folder-per-class layout — no
     manual label files needed for classification mode.)

  2. For Pakistan-specific relevance, ideally supplement PlantVillage
     with your own photographed leaf images of the crops you're
     actually targeting (cotton, wheat, rice, sugarcane) — PlantVillage
     is mostly tomato/potato/pepper and was collected in a lab setting,
     not real Pakistani field conditions. Field photos will generalize
     much better for real farmers.

  3. Install: pip install ultralytics

RUN:
  python train_crop_classifier.py --data ./data --epochs 30 --model yolov8n-cls.pt

OUTPUT:
  runs/classify/train/weights/best.pt  <- copy this into AgriSina and
  point CROP_MODEL_PATH at it (see app/ai_models.py integration below)
"""
import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to data/ folder (train/ and val/ subfolders, one folder per class)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--model", default="yolov8n-cls.pt", help="Base checkpoint to fine-tune from")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    model = YOLO(args.model)  # loads pretrained ImageNet-init classification backbone
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=8,          # early stopping if val accuracy plateaus
        project="runs/classify",
        name="train",
    )

    metrics = model.val()
    print("Final validation metrics:", metrics.results_dict)
    print("\nBest weights saved to: runs/classify/train/weights/best.pt")
    print("Copy this file into AgriSina (e.g. app/models/crop_classifier.pt)")
    print("and set CROP_MODEL_PATH in your .env to point at it.")


if __name__ == "__main__":
    main()