import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        out = self.pool(skip)
        return out, skip


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch * 2, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        diff_h = skip.size(2) - x.size(2)
        diff_w = skip.size(3) - x.size(3)
        x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                       diff_h // 2, diff_h - diff_h // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class WeakSupUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_features=64, depth=4):
        super().__init__()
        self.depth = depth

        enc_channels = [base_features * (2 ** i) for i in range(depth)]
        dec_channels = list(reversed(enc_channels))

        self.encoder = nn.ModuleList()
        ch_in = in_channels
        for ch_out in enc_channels:
            self.encoder.append(EncoderBlock(ch_in, ch_out))
            ch_in = ch_out

        self.bottleneck = ConvBlock(enc_channels[-1], enc_channels[-1] * 2)

        self.decoder = nn.ModuleList()
        ch_in = enc_channels[-1] * 2
        for ch_out in dec_channels:
            self.decoder.append(DecoderBlock(ch_in, ch_out))
            ch_in = ch_out

        self.seg_head = nn.Conv2d(dec_channels[-1], out_channels, kernel_size=1)

        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(enc_channels[-1] * 2, enc_channels[-1]),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(enc_channels[-1], 1),
        )

        self.cam_head = nn.Conv2d(enc_channels[-1] * 2, out_channels, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x, return_cam=False):
        skips = []
        out = x
        for enc in self.encoder:
            out, skip = enc(out)
            skips.append(skip)

        bottleneck_feat = self.bottleneck(out)

        cls_logit = self.cls_head(bottleneck_feat)

        cam = self.cam_head(bottleneck_feat)
        cam_up = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)

        dec_out = bottleneck_feat
        for i, dec in enumerate(self.decoder):
            dec_out = dec(dec_out, skips[self.depth - 1 - i])

        seg_logit = self.seg_head(dec_out)

        if return_cam:
            return seg_logit, cls_logit, cam_up
        return seg_logit, cls_logit

    def infer_mask(self, x, threshold=0.5):
        self.eval()
        with torch.no_grad():
            seg_logit, _ = self.forward(x)
            prob = torch.sigmoid(seg_logit)
            mask = (prob >= threshold).float()
        return mask, prob

    def infer_full(self, x, threshold=0.5):
        self.eval()
        with torch.no_grad():
            seg_logit, cls_logit, cam = self.forward(x, return_cam=True)
            prob = torch.sigmoid(seg_logit)
            mask = (prob >= threshold).float()
            cls_prob = torch.sigmoid(cls_logit).squeeze(-1)
            cam_prob = torch.sigmoid(cam)
        return mask, prob, cls_prob, cam_prob
