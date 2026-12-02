"""
Volet 2D — Étape E : voir ce que le U-Net a appris (test set).

Pour chaque image choisie, écrit checkpoints/visu_unet/<nom>.png :
    image d'entrée | vérité | prédiction | erreurs (rouge) | repérage (cadres + noms)

Le "repérage" transforme la segmentation en détection : pour chaque forme
prédite, on trace la boîte englobante (bounding box) de ses pixels.
(Ici chaque forme n'apparaît qu'une fois par objet ; en général on séparerait
d'abord les composantes connexes.)

    python visualize_unet.py              # les 6 pires images du test (checkpoints_top)
    python visualize_unet.py --ckpt checkpoints/best_unet.pth    # modèle version 1
    python visualize_unet.py -n 10 --random
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import unicodedata

from PIL import Image, ImageDraw, ImageFont

from dataset2d import CLASS_NAMES, RENDERS, load_sample, read_index, renders_dir
from unet import UNet

HERE = Path(__file__).resolve().parent
COLORS = np.array([(0, 0, 0), (0, 200, 0), (255, 220, 0), (255, 105, 180),
                   (255, 60, 0), (0, 220, 220)], dtype=np.uint8)
FR = {"box": "pavé", "cylinder": "cylindre", "sphere": "sphère", "cube": "cube", "pyramid": "pyramide"}


def load_font(size=12):
    """Police avec accents (Arial sous Windows, DejaVu sous Linux) ; sinon police
    par défaut de Pillow, qui ne gère pas les accents -> on les retire."""
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size), True
        except OSError:
            pass
    return ImageFont.load_default(), False


FONT, UNICODE_OK = load_font()


def txt(s):
    return s if UNICODE_OK else unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def image_miou(pred, truth, k=len(CLASS_NAMES)):
    """mIoU sur les formes présentes dans la vérité ou la prédiction (fond exclu)."""
    ious = []
    for c in range(1, k):
        p, t = pred == c, truth == c
        union = (p | t).sum()
        if union:
            ious.append((p & t).sum() / union)
    return float(np.mean(ious)) if ious else 1.0


def detect_boxes(pred, min_pixels=20):
    """Une boîte englobante par classe prédite : (classe, x0, y0, x1, y1, nb pixels)."""
    boxes = []
    for c in range(1, len(CLASS_NAMES)):
        ys, xs = np.nonzero(pred == c)
        if len(xs) >= min_pixels:
            boxes.append((c, xs.min(), ys.min(), xs.max(), ys.max(), len(xs)))
    return boxes


def panel(img, truth, pred, title):
    """img : [C, H, W] dans [0, 1] (canal 0 = gris, canal 1 = hauteur si présent)."""
    _, h, w = img.shape
    rgb = lambda a: np.repeat((a * 255).astype(np.uint8)[..., None], 3, axis=2)  # noqa: E731
    grey = rgb(img[0])
    err = np.where(((pred != truth) & ((pred > 0) | (truth > 0)))[..., None],
                   np.array([230, 0, 0], np.uint8), (grey * 0.35).astype(np.uint8))
    det = Image.fromarray(grey.copy())
    draw = ImageDraw.Draw(det)
    for c, x0, y0, x1, y1, _ in detect_boxes(pred):
        col = tuple(int(v) for v in COLORS[c])
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        draw.text((x0 + 2, max(y0 - 14, 0)), txt(FR[CLASS_NAMES[c]]), fill=col, font=FONT)
    tiles = [grey, COLORS[truth], COLORS[pred], err, np.array(det)]
    names = ["entrée (gris)", "vérité", "prédiction", "erreurs", "repérage"]
    if img.shape[0] > 1:                                   # carte de hauteur
        tiles.insert(1, rgb(img[1]))
        names.insert(1, "entrée (hauteur)")
    k = len(tiles)
    canvas = Image.new("RGB", (k * w + (k - 1) * 6, h + 34), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for i, (t, n) in enumerate(zip(tiles, names)):
        canvas.paste(Image.fromarray(t), (i * (w + 6), 34))
        d.text((i * (w + 6) + 4, 17), txt(n), fill=(60, 60, 60), font=FONT)
    d.text((4, 1), txt(title), fill=(0, 0, 0), font=FONT)
    return canvas


def plot_curves(history, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = list(csv.DictReader(open(history)))
    ep = [int(r["epoch"]) for r in rows]
    col = lambda k: [float(r[k]) for r in rows]  # noqa: E731
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    a1.plot(ep, col("train_loss"), label="train"), a1.plot(ep, col("val_loss"), label="val")
    a1.set_title("Loss (CE pondérée + Dice)"), a1.set_xlabel("époque"), a1.legend()
    a2.plot(ep, col("val_miou_shapes"), lw=2.5, label="val mIoU 5 formes")
    for c in CLASS_NAMES:
        a2.plot(ep, col(f"iou_{c}"), lw=0.8, alpha=0.7, label=f"IoU {c}")
    a2.set_title("IoU validation"), a2.set_xlabel("époque"), a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=HERE / "checkpoints_top" / "best_unet.pth")
    ap.add_argument("--renders", default=None,
                    help="défaut : le dossier d'images utilisé pour l'entraînement")
    ap.add_argument("-n", type=int, default=6)
    ap.add_argument("--random", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    model = UNet(cfg["in_channels"], cfg["num_classes"], cfg["base"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    renders = renders_dir(args.renders or cfg.get("renders", "renders"))   # suit les données déplacées
    input_kind = cfg.get("input", "gray")                       # les modèles v1 n'avaient que le gris
    mean = torch.tensor(np.atleast_1d(cfg["mean"]), dtype=torch.float32)[None, :, None, None]
    std = torch.tensor(np.atleast_1d(cfg["std"]), dtype=torch.float32)[None, :, None, None]
    rows = read_index(renders)["test"]
    results = []
    for r in rows:
        img, truth = load_sample(renders, r, input_kind)
        x = ((torch.from_numpy(img)[None] - mean) / std).to(device)  # même normalisation qu'à l'entraînement
        pred = model(x).argmax(1)[0].cpu().numpy()
        results.append((image_miou(pred, truth), Path(r["image"]).stem, img, truth, pred))

    scores = np.array([s for s, *_ in results])
    print(f"Test : {len(results)} images | mIoU formes par image : moyenne {scores.mean():.4f} | "
          f"médiane {np.median(scores):.4f} | pire {scores.min():.4f}")

    if args.random:
        idx = np.random.default_rng(0).choice(len(results), min(args.n, len(results)), replace=False)
        chosen = [results[i] for i in idx]
    else:
        chosen = sorted(results, key=lambda t: t[0])[:args.n]

    out = args.ckpt.parent / "visu_unet"
    out.mkdir(exist_ok=True)
    for score, name, img, truth, pred in chosen:
        panel(img, truth, pred, f"{name}  -  mIoU formes {score:.3f}").save(out / f"{name}.png")
        found = ", ".join(FR[CLASS_NAMES[c]] for c, *_ in detect_boxes(pred)) or "rien"
        print(f"  {name}: mIoU {score:.3f} | repéré : {found}")
    if (args.ckpt.parent / "history_unet.csv").exists():
        plot_curves(args.ckpt.parent / "history_unet.csv", out / "courbes_unet.png")
    print(f"\nImages écrites dans {out}")


if __name__ == "__main__":
    main()
