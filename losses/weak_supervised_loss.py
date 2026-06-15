import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, cls_logit, label):
        if cls_logit.dim() > 1 and cls_logit.size(1) == 1:
            cls_logit = cls_logit.squeeze(1)
        return self.bce(cls_logit, label.float())


class AreaRegularizationLoss(nn.Module):
    def __init__(self, max_defect_ratio=0.1):
        super().__init__()
        self.max_defect_ratio = max_defect_ratio

    def forward(self, seg_prob, label):
        defect_area = seg_prob.mean(dim=[2, 3])
        defect_area = defect_area.squeeze(1)

        defect_mask = (label == 1).float()
        normal_mask = (label == 0).float()

        normal_loss = defect_area * normal_mask

        excess = F.relu(defect_area - self.max_defect_ratio)
        defect_loss = excess * defect_mask

        return normal_loss.mean() + defect_loss.mean()


class SmoothnessLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, seg_prob):
        dx = seg_prob[:, :, :, 1:] - seg_prob[:, :, :, :-1]
        dy = seg_prob[:, :, 1:, :] - seg_prob[:, :, :-1, :]
        return (dx.abs().mean() + dy.abs().mean()) * 0.5


class CAMConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, seg_prob, cam_prob, label):
        defect_mask = (label == 1).float().view(-1, 1, 1, 1)

        cam_norm = cam_prob / (cam_prob.max() + 1e-8)
        seg_norm = seg_prob / (seg_prob.max() + 1e-8)

        consistency = F.mse_loss(seg_norm, cam_norm, reduction="none")
        consistency = (consistency * defect_mask).sum() / (defect_mask.sum() + 1e-8)

        return consistency


class WeakSupervisedLoss(nn.Module):
    def __init__(self, cls_weight=1.0, area_weight=0.5, smooth_weight=0.3,
                 cam_weight=0.2, max_defect_ratio=0.1):
        super().__init__()
        self.cls_weight = cls_weight
        self.area_weight = area_weight
        self.smooth_weight = smooth_weight
        self.cam_weight = cam_weight

        self.cls_loss = ClassificationLoss()
        self.area_loss = AreaRegularizationLoss(max_defect_ratio)
        self.smooth_loss = SmoothnessLoss()
        self.cam_loss = CAMConsistencyLoss()

    def forward(self, seg_logit, cls_logit, cam_up, label):
        seg_prob = torch.sigmoid(seg_logit)
        cam_prob = torch.sigmoid(cam_up)

        l_cls = self.cls_loss(cls_logit, label)
        l_area = self.area_loss(seg_prob, label)
        l_smooth = self.smooth_loss(seg_prob)
        l_cam = self.cam_loss(seg_prob, cam_prob, label)

        total = (self.cls_weight * l_cls
                 + self.area_weight * l_area
                 + self.smooth_weight * l_smooth
                 + self.cam_weight * l_cam)

        return total, {
            "cls_loss": l_cls.item(),
            "area_loss": l_area.item(),
            "smooth_loss": l_smooth.item(),
            "cam_loss": l_cam.item(),
            "total_loss": total.item(),
        }
