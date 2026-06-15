import os
import csv
import yaml
import torch
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WaferDataset(Dataset):
    def __init__(self, csv_path, image_dir, image_size=256, augmentor=None, is_train=True):
        self.samples = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append({
                    "filename": row["filename"],
                    "label": int(row["label"]),
                })

        self.image_dir = image_dir
        self.image_size = image_size
        self.augmentor = augmentor
        self.is_train = is_train

        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(90),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = os.path.join(self.image_dir, sample["filename"])
        img = Image.open(img_path).convert("L")
        img_tensor = self.transform(img)

        if self.augmentor is not None and self.is_train:
            img_tensor = self.augmentor(img_tensor)

        label = torch.tensor(sample["label"], dtype=torch.long)
        return img_tensor, label


def create_dataloaders(config, augmentor=None):
    ds_cfg = config["dataset"]
    split_dir = config["dataset"].get("split_dir", os.path.dirname(ds_cfg.get("label_csv", "")))

    train_csv = os.path.join(split_dir, "train.csv")
    val_csv = os.path.join(split_dir, "val.csv")

    train_dataset = WaferDataset(
        csv_path=train_csv,
        image_dir=ds_cfg["image_dir"],
        image_size=ds_cfg["image_size"],
        augmentor=augmentor,
        is_train=True,
    )
    val_dataset = WaferDataset(
        csv_path=val_csv,
        image_dir=ds_cfg["image_dir"],
        image_size=ds_cfg["image_size"],
        augmentor=None,
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=ds_cfg["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=ds_cfg["num_workers"],
        pin_memory=True,
    )

    return train_loader, val_loader


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


def mirror_pad_preprocess(img, image_size, pad_ratio=0.125):
    w, h = img.size
    pad_w = max(1, int(w * pad_ratio))
    pad_h = max(1, int(h * pad_ratio))

    arr = np.array(img)
    padded_arr = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    padded_img = Image.fromarray(padded_arr)

    total_w = w + 2 * pad_w
    total_h = h + 2 * pad_h

    x_start = int(round(pad_w / total_w * image_size))
    y_start = int(round(pad_h / total_h * image_size))
    x_end = int(round((pad_w + w) / total_w * image_size))
    y_end = int(round((pad_h + h) / total_h * image_size))

    x_start = max(0, x_start)
    y_start = max(0, y_start)
    x_end = min(image_size, x_end)
    y_end = min(image_size, y_end)

    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    tensor = tfm(padded_img)

    crop_info = {
        "y_start": y_start, "y_end": y_end,
        "x_start": x_start, "x_end": x_end,
    }
    return tensor, crop_info


def crop_inference_output(mask_np, prob_np, crop_info, target_size=None):
    y_s, y_e = crop_info["y_start"], crop_info["y_end"]
    x_s, x_e = crop_info["x_start"], crop_info["x_end"]

    cropped_mask = mask_np[y_s:y_e, x_s:x_e]
    cropped_prob = prob_np[y_s:y_e, x_s:x_e]

    if target_size is not None and (cropped_mask.shape[0] != target_size or cropped_mask.shape[1] != target_size):
        cropped_mask_img = Image.fromarray(cropped_mask * 255).resize(
            (target_size, target_size), Image.NEAREST
        )
        cropped_mask = (np.array(cropped_mask_img) > 127).astype(np.uint8)

        cropped_prob_img = Image.fromarray((cropped_prob * 255).astype(np.uint8)).resize(
            (target_size, target_size), Image.BILINEAR
        )
        cropped_prob = np.array(cropped_prob_img).astype(np.float32) / 255.0

    return cropped_mask, cropped_prob
