import os
import sys
import io
import base64
import tempfile

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from utils import get_device, mirror_pad_preprocess, crop_inference_output
from models.unet import WeakSupUNet

app = FastAPI(
    title="Wafer Pinhole Defect Detection API",
    description="Weakly-supervised segmentation for semiconductor thin-film pinhole defect detection",
    version="1.0.0",
)

model = None
device = None
mask_threshold = 0.5
image_size = 256


class InferenceResult(BaseModel):
    cls_probability: float
    defect_pixel_count: int
    defect_area_ratio: float
    num_pinholes: int
    pinhole_centers: list
    mask_base64: str = ""


class HealthResponse(BaseModel):
    status: str
    device: str
    model_loaded: bool


def load_inference_model(checkpoint_path, threshold=0.5, img_size=256):
    global model, device, mask_threshold, image_size

    device = get_device()
    mask_threshold = threshold
    image_size = img_size

    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    cfg = ckpt.get("config", {})

    model_cfg = cfg.get("model", {"in_channels": 1, "out_channels": 1, "base_features": 64, "depth": 4})
    model = WeakSupUNet(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        base_features=model_cfg["base_features"],
        depth=model_cfg["depth"],
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    print(f"Model loaded from {checkpoint_path}, device={device}, threshold={mask_threshold}")


def find_defect_centers(mask_np, min_area=3):
    try:
        from scipy import ndimage
        labeled, num_features = ndimage.label(mask_np)
        centers = []
        for i in range(1, num_features + 1):
            component = (labeled == i)
            area = component.sum()
            if area < min_area:
                continue
            cy, cx = ndimage.center_of_mass(component)
            centers.append({"x": int(round(cx)), "y": int(round(cy)), "area": int(area)})
        return centers
    except ImportError:
        return []


@app.on_event("startup")
async def startup_event():
    ckpt_path = os.environ.get("CHECKPOINT_PATH", "checkpoints/best_model.pth")
    threshold = float(os.environ.get("MASK_THRESHOLD", "0.5"))
    img_size = int(os.environ.get("IMAGE_SIZE", "256"))

    if os.path.isfile(ckpt_path):
        load_inference_model(ckpt_path, threshold, img_size)
    else:
        print(f"WARNING: Checkpoint not found at {ckpt_path}. "
              f"Model not loaded. Set CHECKPOINT_PATH env variable.")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        device=str(device) if device else "not initialized",
        model_loaded=model is not None,
    )


@app.post("/predict", response_model=InferenceResult)
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("L")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")

    img_tensor, crop_info = mirror_pad_preprocess(img, image_size)
    img_tensor = img_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        mask, prob, cls_prob, _ = model.infer_full(img_tensor, threshold=mask_threshold)

    mask_np = mask.squeeze().cpu().numpy().astype(np.uint8)
    prob_np = prob.squeeze().cpu().numpy()
    cls_p = cls_prob.squeeze().cpu().item()

    mask_np, prob_np = crop_inference_output(mask_np, prob_np, crop_info, target_size=image_size)

    pixel_count = int(mask_np.sum())
    h, w = mask_np.shape
    area_ratio = pixel_count / (h * w)

    centers = find_defect_centers(mask_np)

    mask_img = Image.fromarray(mask_np * 255)
    buf = io.BytesIO()
    mask_img.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return InferenceResult(
        cls_probability=round(cls_p, 6),
        defect_pixel_count=pixel_count,
        defect_area_ratio=round(area_ratio, 6),
        num_pinholes=len(centers),
        pinhole_centers=centers,
        mask_base64=mask_b64,
    )


@app.post("/predict_batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    for file in files:
        try:
            contents = await file.read()
            img = Image.open(io.BytesIO(contents)).convert("L")
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})
            continue

        img_tensor, crop_info = mirror_pad_preprocess(img, image_size)
        img_tensor = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            mask, prob, cls_prob, _ = model.infer_full(img_tensor, threshold=mask_threshold)

        mask_np = mask.squeeze().cpu().numpy().astype(np.uint8)
        prob_np = prob.squeeze().cpu().numpy()
        cls_p = cls_prob.squeeze().cpu().item()

        mask_np, prob_np = crop_inference_output(mask_np, prob_np, crop_info, target_size=image_size)

        pixel_count = int(mask_np.sum())
        h, w = mask_np.shape
        area_ratio = pixel_count / (h * w)
        centers = find_defect_centers(mask_np)

        mask_img = Image.fromarray(mask_np * 255)
        buf = io.BytesIO()
        mask_img.save(buf, format="PNG")
        mask_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        results.append({
            "filename": file.filename,
            "cls_probability": round(cls_p, 6),
            "defect_pixel_count": pixel_count,
            "defect_area_ratio": round(area_ratio, 6),
            "num_pinholes": len(centers),
            "pinhole_centers": centers,
            "mask_base64": mask_b64,
        })

    return JSONResponse(content={"results": results, "count": len(results)})


if __name__ == "__main__":
    import uvicorn
    import argparse

    parser = argparse.ArgumentParser(description="Wafer defect detection API server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--image_size", type=int, default=256)
    args = parser.parse_args()

    os.environ["CHECKPOINT_PATH"] = args.checkpoint
    os.environ["MASK_THRESHOLD"] = str(args.threshold)
    os.environ["IMAGE_SIZE"] = str(args.image_size)

    uvicorn.run(app, host=args.host, port=args.port)
