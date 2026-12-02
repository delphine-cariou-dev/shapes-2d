"""
Version 3, étape 3 : le débruitage sert-il à la reconnaissance des formes ?

Prend le segmenteur U-Net de la version 2 (entraîné sur des images PROPRES) et
le teste sur les images de test :
    1. propres          (référence)
    2. bruitées         (le segmenteur voit un bruit qu'il n'a jamais vu)
    3. débruitées       (bruité -> débruiteur -> segmenteur)
et écrit des planches : bruité | débruité | propre | segmentation sur bruité | sur débruité | vérité.

    python eval_pipeline.py renders_top_noisy --seg checkpoints_top/best_unet.pth \\
        --denoiser checkpoints_denoise_renders_top_noisy/best_denoiser.pth
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset2d import CLASS_NAMES, NUM_CLASSES
from noise_model import psnr
from train_denoiser import ResidualDenoiser, load
from shapesgen import CLASS_COLORS_2D, resolve
from unet import UNet

HERE = Path(__file__).resolve().parent
COLORS = np.array([(0, 0, 0), (0, 200, 0), (255, 220, 0), (255, 105, 180),
                   (255, 60, 0), (0, 220, 220)], dtype=np.uint8)


def miou_shapes(conf):
    tp = np.diag(conf).astype(np.float64)
    iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
    return float(iou[1:].mean()), iou


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("noisy", help="dossier bruité : nom dans shapes-datasets/renders/ ou chemin")
    ap.add_argument("--seg", type=Path, default=HERE / "checkpoints_top" / "best_unet.pth")
    ap.add_argument("--denoiser", type=Path, required=True)
    ap.add_argument("-n", type=int, default=6, help="planches à écrire")
    args = ap.parse_args()
    args.noisy = Path(resolve(args.noisy, "renders"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sck = torch.load(args.seg, map_location=device)
    scfg = sck["config"]
    if scfg.get("input") != "gray+depth":
        raise SystemExit("Le segmenteur doit être un modèle gris + hauteur (version 2, vue de dessus)")
    seg = UNet(scfg["in_channels"], scfg["num_classes"], scfg["base"]).to(device).eval()
    seg.load_state_dict(sck["model_state_dict"])
    mean = torch.tensor(scfg["mean"], dtype=torch.float32, device=device)[None, :, None, None]
    std = torch.tensor(scfg["std"], dtype=torch.float32, device=device)[None, :, None, None]

    dck = torch.load(args.denoiser, map_location=device)
    den = ResidualDenoiser(dck["config"]["channels"], dck["config"]["base"]).to(device).eval()
    den.load_state_dict(dck["model_state_dict"])

    with open(args.noisy / "index.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]

    confs = {k: np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64) for k in ("propre", "bruité", "débruité")}
    psnrs = {"bruité": [], "débruité": []}
    worst = []
    for r in rows:
        d = args.noisy
        clean = np.stack([load(d / r["clean_image"]), load(d / r["clean_depth"])])
        noisy = np.stack([load(d / r["image"]), load(d / r["depth"])])
        truth = np.array(Image.open(d / r["mask"]), dtype=np.int64)
        xn = torch.from_numpy(noisy)[None].to(device)
        xd = den(xn)
        denoised = xd[0].float().cpu().numpy()
        preds = {}
        for name, x in (("propre", torch.from_numpy(clean)[None].to(device)), ("bruité", xn), ("débruité", xd)):
            p = seg((x.float() - mean) / std).argmax(1)[0].cpu().numpy()
            preds[name] = p
            confs[name] += np.bincount(truth.ravel() * NUM_CLASSES + p.ravel(),
                                       minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
        psnrs["bruité"].append(psnr(noisy, clean))
        psnrs["débruité"].append(psnr(denoised, clean))
        err = (preds["bruité"] != truth).mean()
        worst.append((err, Path(r["image"]).stem, noisy, denoised, clean, preds, truth))

    print(f"Test : {len(rows)} images\n")
    print(f"PSNR moyen : bruité {np.mean(psnrs['bruité']):.2f} dB -> débruité {np.mean(psnrs['débruité']):.2f} dB\n")
    print("mIoU des 5 formes avec le segmenteur v2 (entraîné sur images propres) :")
    results = {}
    for name, conf in confs.items():
        m, iou = miou_shapes(conf)
        results[name] = {"miou_shapes": m, "iou": dict(zip(CLASS_NAMES, map(float, iou)))}
        print(f"  {name:<9}: {m:.4f}   (cube {iou[4]:.3f}, pyramide {iou[5]:.3f})")
    out = args.denoiser.parent
    (out / "eval_pipeline.json").write_text(json.dumps(
        {"psnr": {k: float(np.mean(v)) for k, v in psnrs.items()}, "segmentation": results}, indent=1))

    vis = out / "visu_pipeline"
    vis.mkdir(exist_ok=True)
    g = lambda a: np.repeat((np.clip(a, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)  # noqa: E731
    for err, name, noisy, denoised, clean, preds, truth in sorted(worst, key=lambda t: -t[0])[:args.n]:
        top = np.concatenate([g(noisy[0]), g(denoised[0]), g(clean[0])], axis=1)
        mid = np.concatenate([g(noisy[1]), g(denoised[1]), g(clean[1])], axis=1)
        bot = np.concatenate([COLORS[preds["bruité"]], COLORS[preds["débruité"]], COLORS[truth]], axis=1)
        Image.fromarray(np.concatenate([top, mid, bot], axis=0)).save(vis / f"{name}.png")
    print(f"\nPlanches (colonnes : bruité | débruité | propre ; lignes : gris, hauteur, segmentation) "
          f"dans {vis}")


if __name__ == "__main__":
    main()
