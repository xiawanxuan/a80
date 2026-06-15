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
