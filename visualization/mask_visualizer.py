import os
import sys
import argparse
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


COLORS = {
    "mask_red": (255, 0, 0),
    "center_green": (0, 255, 0),
    "contour_cyan": (0, 255, 255),
    "text_white": (255, 255, 255),
}


def overlay_mask(image_rgb, mask, color=(255, 0, 0), alpha=0.4):
    img = np.array(image_rgb).copy()
    mask_bool = mask > 0
    for c in range(3):
        img[:, :, c] = np.where(
            mask_bool,
            (img[:, :, c] * (1 - alpha) + color[c] * alpha).astype(np.uint8),
            img[:, :, c],
        )
    return Image.fromarray(img)


def draw_centers(image_rgb, centers, radius=5, color=(0, 255, 0)):
    draw = ImageDraw.Draw(image_rgb)
    for center in centers:
        x, y = center["x"], center["y"]
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color, outline=(255, 255, 255))
    return image_rgb


def draw_contours(image_rgb, mask, color=(0, 255, 255), width=1):
    try:
        import cv2
        mask_uint8 = (mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        img_cv = np.array(image_rgb)
        cv2.drawContours(img_cv, contours, -1, color, width)
        return Image.fromarray(img_cv)
    except ImportError:
        return image_rgb


def visualize_single(image_path, mask, centers=None, output_path=None, show_info=True):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((mask.shape[1], mask.shape[0]), Image.BILINEAR)

    img = overlay_mask(img, mask, color=COLORS["mask_red"], alpha=0.35)

    if centers:
        img = draw_centers(img, centers, radius=4, color=COLORS["center_green"])

    img = draw_contours(img, mask, color=COLORS["contour_cyan"], width=1)

    if show_info and centers:
        draw = ImageDraw.Draw(img)
        info = f"Pinholes: {len(centers)} | Area: {int(mask.sum())}px"
        draw.text((5, 5), info, fill=COLORS["text_white"])

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        img.save(output_path)

    return img


def batch_visualize(input_dir, mask_dir, results_json=None, output_dir=None, centers_key="pinhole_centers"):
    import json

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(mask_dir), "visualizations")
    os.makedirs(output_dir, exist_ok=True)

    results_map = {}
    if results_json and os.path.isfile(results_json):
        with open(results_json, "r", encoding="utf-8") as f:
            for r in json.load(f):
                results_map[r["filename"]] = r

    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(exts)])

    for fname in files:
        img_path = os.path.join(input_dir, fname)
        base = os.path.splitext(fname)[0]
        mask_path = os.path.join(mask_dir, f"{base}_mask.png")

        if not os.path.exists(mask_path):
            continue

        mask = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)

        centers = None
        if fname in results_map and centers_key in results_map[fname]:
            centers = results_map[fname][centers_key]

        out_path = os.path.join(output_dir, f"{base}_vis.png")
        visualize_single(img_path, mask, centers, out_path)
        print(f"  Visualized: {fname} -> {out_path}")

    print(f"Batch visualization completed. Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Defect mask visualization tool")
    parser.add_argument("--image_path", type=str, help="Single image path")
    parser.add_argument("--mask_path", type=str, help="Single mask path")
    parser.add_argument("--output_path", type=str, help="Output path for single image")
    parser.add_argument("--input_dir", type=str, help="Batch: input image directory")
    parser.add_argument("--mask_dir", type=str, help="Batch: mask directory")
    parser.add_argument("--results_json", type=str, help="Batch: inference results JSON")
    parser.add_argument("--output_dir", type=str, help="Batch: output directory")
    args = parser.parse_args()

    if args.image_path and args.mask_path:
        mask = (np.array(Image.open(args.mask_path).convert("L")) > 127).astype(np.uint8)
        visualize_single(args.image_path, mask, output_path=args.output_path)
        print(f"Saved: {args.output_path}")
    elif args.input_dir and args.mask_dir:
        batch_visualize(args.input_dir, args.mask_dir, args.results_json, args.output_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
