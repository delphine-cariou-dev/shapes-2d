"""
Volet 2D — Étape B : Dataset / DataLoader pour la segmentation d'images.

    x : float32 [B, C, H, W]   C = 1 (gris) ou 2 (gris + hauteur), normalisé
    y : int64   [B, H, W]      classe de chaque pixel (0 fond, 1 box, 2 cylinder,
                               3 sphere, 4 cube, 5 pyramid)

Entrées possibles (--input) :
    gray        l'image ombrée seule (version 1)
    gray+depth  l'image ombrée + la carte de hauteur (version 2, vue de dessus)

Augmentation 2D (train uniquement) :
  - géométrique : retournements horizontal/vertical, rotations de 90°
        -> appliquée à TOUS les canaux ET au masque, de la même façon
        -> pas d'interpolation : un pixel de masque reste une classe entière
  - photométrique : luminosité, contraste, bruit
        -> sur le canal gris seulement (la hauteur est une mesure, pas un éclairage)

Démo :
    python dataset2d.py --renders renders_top
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from shapesgen import CLASS_NAMES_2D, resolve

HERE = Path(__file__).resolve().parent
RENDERS = "renders_top"          # nom dans shapes-datasets/renders/ (ou chemin)
CLASS_NAMES = CLASS_NAMES_2D
NUM_CLASSES = len(CLASS_NAMES)


def renders_dir(renders):
    """Nom dans shapes-datasets/renders/ ou chemin -> dossier."""
    return Path(resolve(renders, "renders"))


def read_index(renders=RENDERS):
    with open(renders_dir(renders) / "index.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}


def default_input(renders):
    """gray+depth si le rendu contient des cartes de hauteur, sinon gray."""
    with open(renders_dir(renders) / "index.csv", newline="") as fh:
        header = next(csv.reader(fh))
    return "gray+depth" if "depth" in header else "gray"


def load_sample(renders, row, input_kind="gray"):
    """-> image float32 [C, H, W] dans [0, 1], masque int64 [H, W]."""
    renders = Path(renders)
    chans = [np.array(Image.open(renders / row["image"]), dtype=np.float32) / 255.0]
    if input_kind == "gray+depth":
        chans.append(np.array(Image.open(renders / row["depth"]), dtype=np.float32) / 255.0)
    mask = np.array(Image.open(renders / row["mask"]), dtype=np.int64)
    return np.stack(chans), mask


# ---------------------------------------------------------------------------
# Statistiques calculées sur le TRAIN seulement (normalisation + poids)
# ---------------------------------------------------------------------------
def compute_stats(renders, train_rows, input_kind, max_images=1000, seed=0):
    rng = np.random.default_rng(seed)
    rows = [train_rows[i] for i in rng.choice(len(train_rows), min(max_images, len(train_rows)),
                                              replace=False)]
    s = s2 = n = 0
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for r in rows:
        img, mask = load_sample(renders, r, input_kind)
        s = s + img.sum(axis=(1, 2))
        s2 = s2 + (img ** 2).sum(axis=(1, 2))
        n += img.shape[1] * img.shape[2]
        counts += np.bincount(mask.ravel(), minlength=NUM_CLASSES)
    mean = s / n
    std = np.sqrt(s2 / n - mean ** 2)
    freqs = counts / counts.sum()
    weights = 1.0 / np.log(1.02 + freqs)          # même formule (ENet) qu'en 3D
    stats = {"input": input_kind, "mean": mean.tolist(), "std": std.tolist(),
             "freqs": freqs.tolist(), "weights": weights.tolist()}
    (Path(renders) / f"stats_{input_kind.replace('+', '_')}.json").write_text(json.dumps(stats, indent=1))
    return stats


# ---------------------------------------------------------------------------
class SegDataset2D(Dataset):
    def __init__(self, renders, rows, input_kind, mean, std, train):
        self.renders, self.rows, self.input_kind, self.train = Path(renders), rows, input_kind, train
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        img, mask = load_sample(self.renders, self.rows[idx], self.input_kind)
        x, y = torch.from_numpy(img), torch.from_numpy(mask)       # [C, H, W], [H, W]

        if self.train:
            # torch.rand utilise le générateur de PyTorch, que le DataLoader
            # initialise différemment dans chaque worker -> pas de doublons
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)                       # miroir horizontal
            if torch.rand(1) < 0.5:
                x, y = x.flip(-2), y.flip(-2)                       # miroir vertical
            k = int(torch.randint(0, 4, (1,)))
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
            # photométrique : canal gris seulement, et seulement sur l'objet (fond = 0)
            g = x[0:1]
            fg = (g > 0).float()
            gain = 0.8 + 0.4 * torch.rand(1)                        # contraste
            bias = 0.1 * (torch.rand(1) - 0.5)                      # luminosité
            g = (g * gain + bias * fg + 0.02 * torch.randn_like(g) * fg).clamp(0, 1)
            x = torch.cat([g, x[1:]], dim=0)

        x = (x - self.mean) / self.std                              # normalisation par canal
        return x.contiguous(), y.contiguous()


def make_loaders(renders=RENDERS, batch_size=16, num_workers=0, input_kind=None):
    renders = renders_dir(renders)
    input_kind = input_kind or default_input(renders)
    split = read_index(renders)
    stats = compute_stats(renders, split["train"], input_kind)
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    mk = lambda s, train: SegDataset2D(renders, split[s], input_kind,  # noqa: E731
                                       stats["mean"], stats["std"], train)
    loaders = {
        "train": DataLoader(mk("train", True), shuffle=True, drop_last=True, **common),
        "val": DataLoader(mk("val", False), shuffle=False, **common),
        "test": DataLoader(mk("test", False), shuffle=False, **common),
    }
    return loaders, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", default=RENDERS, help="nom dans shapes-datasets/renders/ ou chemin")
    ap.add_argument("--input", choices=["gray", "gray+depth"], default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    loaders, stats = make_loaders(args.renders, args.batch_size, input_kind=args.input)
    for s, dl in loaders.items():
        print(f"{s:<5}: {len(dl.dataset):>5} images -> {len(dl):>4} batchs")
    x, y = next(iter(loaders["train"]))
    print(f"\nentrée : {stats['input']} | batch : x {tuple(x.shape)} {x.dtype} | y {tuple(y.shape)} {y.dtype}")
    print(f"normalisation : mean={np.round(stats['mean'], 4)} std={np.round(stats['std'], 4)}")
    print("\nclasse        % pixels   poids")
    for c, f, w in zip(CLASS_NAMES, stats["freqs"], stats["weights"]):
        print(f"{c:<12}{100 * f:8.2f} %{w:8.2f}")


if __name__ == "__main__":
    main()
