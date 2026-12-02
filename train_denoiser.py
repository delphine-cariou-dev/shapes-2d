"""
Version 3, étape 2 : entraîner un DÉBRUITEUR (denoiser) -> checkpoints_denoise/best_denoiser.pth

Entrée  : image grise + carte de hauteur BRUITÉES   [B, 2, H, W]
Sortie  : image grise + carte de hauteur PROPRES    [B, 2, H, W]

  - modèle : le même U-Net qu'en segmentation, mais avec 2 sorties continues
    (une valeur par pixel et par canal) au lieu de 6 scores de classes :
    c'est une RÉGRESSION, plus une classification
  - apprentissage résiduel (residual learning, comme DnCNN) : le réseau prédit
    le BRUIT, et on le soustrait :  propre = bruité - bruit_prédit
    -> plus facile : l'image est déjà presque juste, il ne reste que la différence
  - loss L1 (moyenne des |écarts|) : moins de flou que la L2 (MSE)
  - mesure : PSNR en dB (plus haut = mieux), comparé au PSNR de l'entrée bruitée
  - entraînement : bruit NEUF tiré à chaque passage sur les images propres
    (variété infinie) ; validation/test : le bruit FIGÉ de add_noise.py

    python train_denoiser.py renders_top_noisy --epochs 2                  # essai
    python train_denoiser.py renders_top_noisy --num-workers 4             # vrai entraînement
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from noise_model import add_noise
from shapesgen import resolve
from unet import UNet, count_parameters

HERE = Path(__file__).resolve().parent


def load(path):
    return np.array(Image.open(path), dtype=np.float32) / 255.0


class DenoiseDataset(Dataset):
    """Renvoie (bruité [2,H,W], propre [2,H,W]) dans [0, 1]."""

    def __init__(self, noisy_dir, rows, train, level=1.0):
        self.dir, self.rows, self.train, self.level = Path(noisy_dir), rows, train, level

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        clean = np.stack([load(self.dir / r["clean_image"]), load(self.dir / r["clean_depth"])])
        if self.train:
            # bruit neuf ; graine tirée du générateur PyTorch (différent par worker)
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
            noisy = np.stack(add_noise(clean[0], clean[1], rng, self.level))
        else:
            noisy = np.stack([load(self.dir / r["image"]), load(self.dir / r["depth"])])
        x, y = torch.from_numpy(noisy), torch.from_numpy(clean)
        if self.train:                                   # même transformation sur les deux
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if torch.rand(1) < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            k = int(torch.randint(0, 4, (1,)))
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
        return x.contiguous(), y.contiguous()


class ResidualDenoiser(torch.nn.Module):
    """propre = bruité - U-Net(bruité)"""

    def __init__(self, channels=2, base=32):
        super().__init__()
        self.unet = UNet(channels, channels, base)

    def forward(self, x):
        return (x - self.unet(x)).clamp(0, 1)


def psnr_per_channel(pred, target):
    """PSNR moyen par image, pour chaque canal -> tenseur [2]."""
    mse = ((pred.float() - target.float()) ** 2).mean(dim=(2, 3)).clamp(min=1e-10)   # [B, 2]
    return (10 * torch.log10(1.0 / mse)).sum(dim=0)                                   # somme sur B


def run_epoch(model, loader, device, optimizer=None, scaler=None, use_amp=False):
    train = optimizer is not None
    model.train(train)
    tot_loss, n = 0.0, 0
    psnr_in, psnr_out = torch.zeros(2), torch.zeros(2)
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = F.l1_loss(out.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            tot_loss += loss.item() * x.size(0)
            n += x.size(0)
            psnr_in += psnr_per_channel(x, y).cpu()
            psnr_out += psnr_per_channel(out.detach(), y).cpu()
    return {"loss": tot_loss / n, "psnr_in": (psnr_in / n).tolist(), "psnr_out": (psnr_out / n).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("noisy", help="nom dans shapes-datasets/renders/ (ex. renders_top_noisy) ou chemin")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="défaut : checkpoints_denoise_<dossier>")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.noisy = Path(resolve(args.noisy, "renders"))

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    args.out = args.out or HERE / f"checkpoints_denoise_{args.noisy.name}"
    args.out.mkdir(parents=True, exist_ok=True)

    with open(args.noisy / "index.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if "clean_image" not in rows[0]:
        raise SystemExit(f"{args.noisy} n'est pas un dossier bruité : lancer d'abord add_noise.py")
    level = float(rows[0].get("noise_level", 1.0))
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    common = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    loaders = {"train": DataLoader(DenoiseDataset(args.noisy, split["train"], True, level),
                                   shuffle=True, drop_last=True, **common),
               "val": DataLoader(DenoiseDataset(args.noisy, split["val"], False), **common),
               "test": DataLoader(DenoiseDataset(args.noisy, split["test"], False), **common)}

    model = ResidualDenoiser(2, args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    config = {"channels": 2, "base": args.base, "noisy": str(args.noisy.resolve()), "noise_level": level}
    print(f"device {device} | AMP {use_amp} | {count_parameters(model):,} paramètres | "
          f"train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])}\n")

    best = -1.0
    with open(args.out / "history_denoise.csv", "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "lr", "train_loss", "val_loss", "val_psnr_in_gray", "val_psnr_in_depth",
                      "val_psnr_out_gray", "val_psnr_out_depth"])
        for epoch in range(1, args.epochs + 1):
            t0, lr = time.time(), optimizer.param_groups[0]["lr"]
            tr = run_epoch(model, loaders["train"], device, optimizer, scaler, use_amp)
            va = run_epoch(model, loaders["val"], device, use_amp=use_amp)
            scheduler.step()
            score = float(np.mean(va["psnr_out"]))
            improved = score > best
            if improved:
                best = score
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                            "best_val_psnr": best, "config": config}, args.out / "best_denoiser.pth")
            log.writerow([epoch, lr, tr["loss"], va["loss"], *va["psnr_in"], *va["psnr_out"]])
            fh.flush()
            print(f"ep {epoch:3d} | lr {lr:.1e} | train L1 {tr['loss']:.4f} | val L1 {va['loss']:.4f} | "
                  f"PSNR gris {va['psnr_in'][0]:.1f} -> {va['psnr_out'][0]:.1f} dB, "
                  f"hauteur {va['psnr_in'][1]:.1f} -> {va['psnr_out'][1]:.1f} dB | "
                  f"{time.time() - t0:5.1f}s {'*' if improved else ''}")

    ckpt = torch.load(args.out / "best_denoiser.pth", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    te = run_epoch(model, loaders["test"], device, use_amp=use_amp)
    print(f"\n=== TEST (best_denoiser.pth, époque {ckpt['epoch']}) ===")
    print(f"gris    : {te['psnr_in'][0]:.2f} dB (bruité) -> {te['psnr_out'][0]:.2f} dB (débruité)")
    print(f"hauteur : {te['psnr_in'][1]:.2f} dB (bruité) -> {te['psnr_out'][1]:.2f} dB (débruité)")
    (args.out / "eval_test_denoise.json").write_text(json.dumps(te, indent=1))


if __name__ == "__main__":
    main()
