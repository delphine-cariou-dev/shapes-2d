"""
Volet 2D — Étape C : le modèle U-Net (Ronneberger et al., 2015).

   entrée [B,1,256,256]
     │  ENCODEUR (contracting path) : on "résume" l'image
     ├─ bloc 32  ───────────────────────────────┐ skip connection
     ├─ maxpool → bloc 64  ───────────────────┐ │
     ├─ maxpool → bloc 128 ─────────────────┐ │ │
     ├─ maxpool → bloc 256 ───────────────┐ │ │ │
     ├─ maxpool → bloc 512 (bottleneck)   │ │ │ │   16x16 pixels, très "sémantique"
     │  DÉCODEUR (expanding path) : on redessine l'image en détail
     ├─ up + concat ←─────────────────────┘ │ │ │
     ├─ up + concat ←───────────────────────┘ │ │
     ├─ up + concat ←─────────────────────────┘ │
     ├─ up + concat ←───────────────────────────┘
     └─ conv 1x1 → logits [B, 6, 256, 256]   (un score par classe et par pixel)

Bloc = (Conv 3x3 → BatchNorm → ReLU) x 2.
Les skip connections ramènent les détails fins (bords) que l'encodeur a perdus.

    python unet.py      # tests de forme + loss initiale
"""

import math

import torch
import torch.nn as nn


class DoubleConv(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )


class Up(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_out, kernel_size=2, stride=2)  # x2 en taille
        self.conv = DoubleConv(2 * c_out, c_out)                             # après concat

    def forward(self, x, skip):
        x = self.up(x)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=6, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]   # 32, 64, 128, 256, 512
        self.inc = DoubleConv(in_channels, c[0])
        self.downs = nn.ModuleList([nn.Sequential(nn.MaxPool2d(2), DoubleConv(c[i], c[i + 1]))
                                    for i in range(4)])
        self.ups = nn.ModuleList([Up(c[i + 1], c[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(c[0], num_classes, kernel_size=1)

    def forward(self, x):                      # x [B, 1, H, W], H et W multiples de 16
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = skips.pop()                        # bottleneck
        for up in self.ups:
            x = up(x, skips.pop())
        return self.head(x)                    # [B, K, H, W]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    print(f"U-Net : {count_parameters(model):,} paramètres | device : {device}")
    x = torch.randn(2, 1, 256, 256, device=device)
    y = torch.randint(0, 6, (2, 256, 256), device=device)
    logits = model(x)
    print(f"entrée {tuple(x.shape)} -> logits {tuple(logits.shape)}")
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    print(f"loss initiale {loss.item():.3f} (attendu ~ ln(6) = {math.log(6):.3f})")


if __name__ == "__main__":
    main()
