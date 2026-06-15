import os
import sys
import time
import math
import argparse
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import load_config, set_seed, get_device, create_dataloaders, AverageMeter
from models.unet import WeakSupUNet
from losses.weak_supervised_loss import WeakSupervisedLoss
from augmentation.noise_augment import WaferNoiseAugmentor


def build_optimizer(model, config):
    train_cfg = config["training"]
    return torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )


def build_scheduler(optimizer, config):
    train_cfg = config["training"]
    sched_type = train_cfg.get("scheduler", "cosine")
    if sched_type == "cosine":
        return CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"], eta_min=1e-6)
    elif sched_type == "step":
        return StepLR(optimizer, step_size=30, gamma=0.1)
    return None


def warmup_lr(optimizer, epoch, warmup_epochs, base_lr):
    if epoch < warmup_epochs:
        lr = base_lr * (epoch + 1) / warmup_epochs
        for pg in optimizer.param_groups:
            pg["lr"] = lr


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    loss_meter = AverageMeter()

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        seg_logit, cls_logit, cam_up = model(images, return_cam=True)

        loss, loss_dict = criterion(seg_logit, cls_logit, cam_up, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_meter.update(loss.item(), images.size(0))

        if (batch_idx + 1) % 20 == 0:
            print(f"  Epoch [{epoch}] Step [{batch_idx + 1}/{len(loader)}] "
                  f"Loss: {loss_meter.avg:.4f} "
                  f"(cls={loss_dict['cls_loss']:.4f} area={loss_dict['area_loss']:.4f} "
                  f"smooth={loss_dict['smooth_loss']:.4f} cam={loss_dict['cam_loss']:.4f})")

    return loss_meter.avg


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        seg_logit, cls_logit, cam_up = model(images, return_cam=True)
        loss, loss_dict = criterion(seg_logit, cls_logit, cam_up, labels)

        loss_meter.update(loss.item(), images.size(0))

        cls_prob = torch.sigmoid(cls_logit).squeeze(-1)
        preds = (cls_prob >= 0.5).long()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    acc = correct / total if total > 0 else 0.0
    return loss_meter.avg, acc


def main():
    parser = argparse.ArgumentParser(description="Train weakly-supervised wafer defect segmentation")
    parser.add_argument("--config", type=str, default="config/train_config.yaml",
                        help="Path to training config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["project"]["seed"])
    device = get_device()

    augmentor = WaferNoiseAugmentor(config.get("augmentation", {}))
    train_loader, val_loader = create_dataloaders(config, augmentor)

    model_cfg = config["model"]
    model = WeakSupUNet(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        base_features=model_cfg["base_features"],
        depth=model_cfg["depth"],
    ).to(device)

    loss_cfg = config["loss"]
    criterion = WeakSupervisedLoss(
        cls_weight=loss_cfg["cls_weight"],
        area_weight=loss_cfg["area_weight"],
        smooth_weight=loss_cfg["smooth_weight"],
        cam_weight=loss_cfg.get("cam_weight", 0.2),
        max_defect_ratio=loss_cfg["max_defect_ratio"],
    )

    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    warmup_epochs = config["training"].get("warmup_epochs", 0)

    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    ckpt_dir = os.path.join(os.path.dirname(args.config), "..", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    epochs = config["training"]["epochs"]
    print(f"Training started: {epochs} epochs, device={device}")

    for epoch in range(start_epoch, epochs):
        if epoch < warmup_epochs:
            warmup_lr(optimizer, epoch, warmup_epochs, config["training"]["lr"])

        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        if scheduler is not None and epoch >= warmup_epochs:
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch}/{epochs}] train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"lr={lr:.6f} time={elapsed:.1f}s")

        ckpt_path = os.path.join(ckpt_dir, "latest_model.pth")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "config": config,
        }, ckpt_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(ckpt_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "config": config,
            }, best_path)
            print(f"  -> Best model saved (val_loss={val_loss:.4f})")

    print("Training completed.")


if __name__ == "__main__":
    main()
