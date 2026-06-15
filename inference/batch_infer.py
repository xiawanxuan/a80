import os
import sys
import json
import argparse
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from utils import load_config, get_device, mirror_pad_preprocess, crop_inference_output
from models.unet import WeakSupUNet


def load_model(checkpoint_path, device, model_cfg=None):
    if model_cfg is None:
        model_cfg = {"in_channels": 1, "out_channels": 1, "base_features": 64, "depth": 4}

    model = WeakSupUNet(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        base_features=model_cfg["base_features"],
        depth=model_cfg["depth"],
    )

    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def find_defect_centers(mask_np, min_area=3):
    from scipy import ndimage
    labeled, num_features = ndimage.label(mask_np)
    centers = []
    for i in range(1, num_features + 1):
        component = (labeled == i)
        area = component.sum()
        if area < min_area:
            continue
        cy, cx = ndimage.center_of_mass(component)
        centers.append({
            "x": int(round(cx)),
            "y": int(round(cy)),
            "area": int(area),
        })
    return centers


def infer_single(model, img_pil, device, image_size=256, threshold=0.5):
    img_tensor, crop_info = mirror_pad_preprocess(img_pil, image_size)
    image_tensor = img_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        mask, prob, cls_prob, cam_prob = model.infer_full(image_tensor, threshold=threshold)

    mask_np = mask.squeeze().cpu().numpy().astype(np.uint8)
    prob_np = prob.squeeze().cpu().numpy()
    cls_prob_val = cls_prob.squeeze().cpu().item()

    mask_np, prob_np = crop_inference_output(mask_np, prob_np, crop_info, target_size=image_size)

    pixel_count = int(mask_np.sum())
    h, w = mask_np.shape
    total_area_ratio = pixel_count / (h * w)

    centers = find_defect_centers(mask_np)

    return {
        "mask": mask_np,
        "probability_map": prob_np,
        "cls_probability": cls_prob_val,
        "defect_pixel_count": pixel_count,
        "defect_area_ratio": float(total_area_ratio),
        "pinhole_centers": centers,
        "num_pinholes": len(centers),
    }


def batch_infer(model, input_dir, output_dir, device, image_size=256, threshold=0.5, batch_size=4):
    os.makedirs(output_dir, exist_ok=True)
    mask_dir = os.path.join(output_dir, "masks")
    os.makedirs(mask_dir, exist_ok=True)

    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(exts)])
    if not files:
        print(f"No image files found in {input_dir}")
        return []

    results = []
    for i in range(0, len(files), batch_size):
        batch_files = files[i : i + batch_size]
        batch_tensors = []
        batch_crop_infos = []

        for fname in batch_files:
            img = Image.open(os.path.join(input_dir, fname)).convert("L")
            img_tensor, crop_info = mirror_pad_preprocess(img, image_size)
            batch_tensors.append(img_tensor)
            batch_crop_infos.append(crop_info)

        tensors = torch.stack(batch_tensors).to(device)

        with torch.no_grad():
            masks, probs, cls_probs, cam_probs = model.infer_full(tensors, threshold=threshold)

        for j, fname in enumerate(batch_files):
            mask_np = masks[j].squeeze().cpu().numpy().astype(np.uint8)
            prob_np = probs[j].squeeze().cpu().numpy()
            cls_p = cls_probs[j].cpu().item()

            mask_np, prob_np = crop_inference_output(
                mask_np, prob_np, batch_crop_infos[j], target_size=image_size
            )

            pixel_count = int(mask_np.sum())
            h, w = mask_np.shape
            area_ratio = pixel_count / (h * w)
            centers = find_defect_centers(mask_np)

            base = os.path.splitext(fname)[0]
            mask_out = os.path.join(mask_dir, f"{base}_mask.png")
            Image.fromarray(mask_np * 255).save(mask_out)

            result = {
                "filename": fname,
                "cls_probability": float(cls_p),
                "defect_pixel_count": pixel_count,
                "defect_area_ratio": float(area_ratio),
                "num_pinholes": len(centers),
                "pinhole_centers": centers,
                "mask_path": mask_out,
            }
            results.append(result)
            print(f"  [{i + j + 1}/{len(files)}] {fname} -> "
                  f"cls_prob={cls_p:.4f} pinholes={len(centers)} area_ratio={area_ratio:.4f}")

    summary_path = os.path.join(output_dir, "inference_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nBatch inference completed. {len(results)} images processed.")
    print(f"Results saved to: {summary_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Batch wafer image inference")
    parser.add_argument("--config", type=str, default="config/train_config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--input_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device()

    ckpt_path = args.checkpoint or config["inference"]["checkpoint_path"]
    input_dir = args.input_dir or config["inference"]["input_dir"]
    output_dir = args.output_dir or config["inference"]["output_dir"]
    threshold = args.threshold or config["inference"]["mask_threshold"]
    batch_size = args.batch_size or config["inference"]["batch_size"]
    image_size = config["dataset"]["image_size"]

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_cfg = ckpt.get("config", {}).get("model", config["model"])

    model = load_model(ckpt_path, device, model_cfg)
    batch_infer(model, input_dir, output_dir, device, image_size, threshold, batch_size)


if __name__ == "__main__":
    main()
