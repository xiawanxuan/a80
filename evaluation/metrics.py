import os
import sys
import json
import argparse
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from utils import load_config, get_device
from models.unet import WeakSupUNet


def compute_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection) / float(union)


def compute_dice(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    total = pred_mask.sum() + gt_mask.sum()
    if total == 0:
        return 1.0 if intersection == 0 else 0.0
    return 2.0 * float(intersection) / float(total)


def compute_pixel_accuracy(pred_mask, gt_mask):
    correct = (pred_mask == gt_mask).sum()
    total = pred_mask.size
    return float(correct) / float(total)


def compute_precision_recall_f1(pred_mask, gt_mask):
    tp = np.logical_and(pred_mask == 1, gt_mask == 1).sum()
    fp = np.logical_and(pred_mask == 1, gt_mask == 0).sum()
    fn = np.logical_and(pred_mask == 0, gt_mask == 1).sum()

    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1


def compute_cls_metrics(cls_probs, labels, threshold=0.5):
    preds = (np.array(cls_probs) >= threshold).astype(int)
    labels = np.array(labels).astype(int)

    tp = ((preds == 1) & (labels == 1)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()

    accuracy = (tp + tn) / len(labels) if len(labels) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def evaluate_dataset(model, image_dir, mask_dir, label_csv, device, image_size=256,
                     mask_threshold=0.5, iou_threshold=0.5):
    import csv

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
    ])

    samples = []
    with open(label_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(row)

    ious, dices, f1s, pixel_accs = [], [], [], []
    precisions, recalls = [], []
    cls_probs, labels = [], []

    for sample in samples:
        fname = sample["filename"]
        label = int(sample["label"])
        labels.append(label)

        img_path = os.path.join(image_dir, fname)
        img = Image.open(img_path).convert("L")
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            mask, prob, cls_prob, _ = model.infer_full(img_tensor, threshold=mask_threshold)

        pred_mask = mask.squeeze().cpu().numpy().astype(np.uint8)
        cls_p = cls_prob.squeeze().cpu().item()
        cls_probs.append(cls_p)

        base = os.path.splitext(fname)[0]
        gt_mask_path = os.path.join(mask_dir, f"{base}.png")
        if os.path.exists(gt_mask_path):
            gt_img = Image.open(gt_mask_path).convert("L")
            gt_img = mask_transform(gt_img)
            gt_mask = (np.array(gt_img) > 127).astype(np.uint8)

            iou = compute_iou(pred_mask, gt_mask)
            dice = compute_dice(pred_mask, gt_mask)
            px_acc = compute_pixel_accuracy(pred_mask, gt_mask)
            prec, rec, f1 = compute_precision_recall_f1(pred_mask, gt_mask)

            ious.append(iou)
            dices.append(dice)
            f1s.append(f1)
            pixel_accs.append(px_acc)
            precisions.append(prec)
            recalls.append(rec)

    seg_metrics = {}
    if ious:
        seg_metrics = {
            "mean_iou": float(np.mean(ious)),
            "mean_dice": float(np.mean(dices)),
            "mean_f1": float(np.mean(f1s)),
            "mean_pixel_accuracy": float(np.mean(pixel_accs)),
            "mean_precision": float(np.mean(precisions)),
            "mean_recall": float(np.mean(recalls)),
            "num_samples_with_gt": len(ious),
        }
    else:
        seg_metrics = {"message": "No ground truth masks found for pixel-level evaluation"}

    cls_metrics = compute_cls_metrics(cls_probs, labels)

    results = {
        "segmentation_metrics": seg_metrics,
        "classification_metrics": cls_metrics,
        "total_samples": len(samples),
        "mask_threshold": mask_threshold,
        "iou_threshold": iou_threshold,
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate wafer defect segmentation model")
    parser.add_argument("--config", type=str, default="config/train_config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--mask_dir", type=str, default=None, help="Ground truth mask directory")
    parser.add_argument("--label_csv", type=str, default=None, help="CSV with filename,label columns")
    parser.add_argument("--output_json", type=str, default=None, help="Path to save evaluation results")
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device()

    ckpt_path = args.checkpoint or config["inference"]["checkpoint_path"]
    image_dir = args.image_dir or config["inference"]["input_dir"]
    mask_dir = args.mask_dir or os.path.join(os.path.dirname(image_dir), "masks")
    label_csv = args.label_csv or config["dataset"].get("label_csv", "")
    mask_threshold = config["inference"]["mask_threshold"]
    iou_threshold = config["evaluation"]["iou_threshold"]
    image_size = config["dataset"]["image_size"]

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_cfg = ckpt.get("config", {}).get("model", config["model"])

    model = WeakSupUNet(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        base_features=model_cfg["base_features"],
        depth=model_cfg["depth"],
    )
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.to(device)
    model.eval()

    results = evaluate_dataset(
        model, image_dir, mask_dir, label_csv, device,
        image_size, mask_threshold, iou_threshold,
    )

    print("\n=== Evaluation Results ===")
    print(f"Total samples: {results['total_samples']}")
    if "mean_iou" in results["segmentation_metrics"]:
        sm = results["segmentation_metrics"]
        print(f"Mean IoU:            {sm['mean_iou']:.4f}")
        print(f"Mean Dice:           {sm['mean_dice']:.4f}")
        print(f"Mean F1:             {sm['mean_f1']:.4f}")
        print(f"Mean Pixel Accuracy: {sm['mean_pixel_accuracy']:.4f}")
        print(f"Mean Precision:      {sm['mean_precision']:.4f}")
        print(f"Mean Recall:         {sm['mean_recall']:.4f}")
    else:
        print("Segmentation: No GT masks available for pixel-level metrics")

    cm = results["classification_metrics"]
    print(f"\nClassification Accuracy:  {cm['accuracy']:.4f}")
    print(f"Classification Precision: {cm['precision']:.4f}")
    print(f"Classification Recall:    {cm['recall']:.4f}")
    print(f"Classification F1:        {cm['f1']:.4f}")

    out_path = args.output_json or os.path.join(config["inference"]["output_dir"], "evaluation_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
