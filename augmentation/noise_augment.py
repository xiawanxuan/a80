import torch
import numpy as np


class WaferNoiseAugmentor:
    def __init__(self, config=None):
        cfg = config or {}
        self.gaussian_std = cfg.get("gaussian_noise_std", 0.02)
        self.poisson_scale = cfg.get("poisson_scale", 1.0)
        self.pepper_prob = cfg.get("pepper_prob", 0.01)
        self.salt_prob = cfg.get("salt_prob", 0.01)
        self.erasing_prob = cfg.get("random_erasing_prob", 0.1)
        self.erasing_scale = cfg.get("random_erasing_scale", [0.02, 0.15])

    def add_gaussian_noise(self, img_tensor, std=None):
        s = std if std is not None else self.gaussian_std
        noise = torch.randn_like(img_tensor) * s
        return torch.clamp(img_tensor + noise, 0.0, 1.0)

    def add_poisson_noise(self, img_tensor, scale=None):
        sc = scale if scale is not None else self.poisson_scale
        img_scaled = img_tensor * sc * 255.0
        img_scaled = torch.clamp(img_scaled, 0, None)
        noisy = torch.poisson(img_scaled) / (sc * 255.0)
        return torch.clamp(noisy, 0.0, 1.0)

    def add_salt_pepper(self, img_tensor, salt_prob=None, pepper_prob=None):
        sp = salt_prob if salt_prob is not None else self.salt_prob
        pp = pepper_prob if pepper_prob is not None else self.pepper_prob
        result = img_tensor.clone()
        salt_mask = torch.rand_like(img_tensor) < sp
        pepper_mask = torch.rand_like(img_tensor) < pp
        result[salt_mask] = 1.0
        result[pepper_mask] = 0.0
        return result

    def add_speckle_noise(self, img_tensor, std=0.05):
        noise = torch.randn_like(img_tensor) * std
        return torch.clamp(img_tensor + img_tensor * noise, 0.0, 1.0)

    def random_erasing(self, img_tensor, prob=None, scale_range=None):
        p = prob if prob is not None else self.erasing_prob
        sr = scale_range if scale_range is not None else self.erasing_scale

        if torch.rand(1).item() > p:
            return img_tensor

        result = img_tensor.clone()
        c, h, w = result.shape
        area = h * w
        erase_area = area * (sr[0] + torch.rand(1).item() * (sr[1] - sr[0]))
        aspect = 0.5 + torch.rand(1).item()
        eh = int(round(np.sqrt(erase_area * aspect)))
        ew = int(round(np.sqrt(erase_area / aspect)))
        eh = min(eh, h)
        ew = min(ew, w)
        y = torch.randint(0, h - eh + 1, (1,)).item()
        x = torch.randint(0, w - ew + 1, (1,)).item()
        result[:, y : y + eh, x : x + ew] = 0.0
        return result

    def __call__(self, img_tensor):
        result = img_tensor
        result = self.add_gaussian_noise(result)
        if torch.rand(1).item() < 0.3:
            result = self.add_poisson_noise(result)
        if torch.rand(1).item() < 0.2:
            result = self.add_salt_pepper(result)
        if torch.rand(1).item() < 0.2:
            result = self.add_speckle_noise(result)
        result = self.random_erasing(result)
        return result
