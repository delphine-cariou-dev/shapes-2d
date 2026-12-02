"""
Version 3, étape 1 : fabriquer une copie BRUITÉE des vues de dessus.

Lit un dossier de rendus propres (ex. renders_top) et écrit dans un nouveau
dossier (ex. renders_top_noisy) :
    images/   image grise bruitée
    depth/    carte de hauteur bruitée (trous, arêtes perdues, bruit)
    index.csv mêmes colonnes que l'original + clean_image / clean_depth
              (chemins vers les images propres, cibles du débruitage)
Les masques ne sont pas recopiés : index.csv pointe vers ceux du dossier propre.

Le bruit est tiré une fois pour toutes (graine fixe) : la validation et le test
sont ainsi identiques d'un essai à l'autre. Pour l'entraînement du débruiteur,
train_denoiser.py retire un bruit NEUF à chaque passage (plus de variété).

    python add_noise.py renders_top renders_top_noisy
    python add_noise.py renders_top renders_top_noisy2 --level 2      # deux fois plus de bruit
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from noise_model import add_noise, psnr
from shapesgen import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean", help="rendus propres : nom dans shapes-datasets/renders/ (ex. renders_top)")
    ap.add_argument("noisy", help="sortie : nom dans shapes-datasets/renders/ (ex. renders_top_noisy)")
    ap.add_argument("--level", type=float, default=1.0, help="intensité du bruit (1 = défaut)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.clean, args.noisy = Path(resolve(args.clean, "renders")), Path(resolve(args.noisy, "renders"))

    with open(args.clean / "index.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if "depth" not in rows[0]:
        raise SystemExit(f"{args.clean} n'a pas de cartes de hauteur : relancer render_views.py (vue de dessus)")
    for sub in ("images", "depth"):
        (args.noisy / sub).mkdir(parents=True, exist_ok=True)

    rel = Path(os.path.relpath(args.clean.resolve(), args.noisy.resolve()))   # ex. ../renders_top
    rng = np.random.default_rng(args.seed)
    scores = {"gray": [], "depth": []}
    t0 = time.time()
    with open(args.noisy / "index.csv", "w", newline="") as fh:
        fields = list(rows[0].keys()) + ["clean_image", "clean_depth", "noise_level"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            gray = np.array(Image.open(args.clean / r["image"]), dtype=np.float32) / 255
            depth = np.array(Image.open(args.clean / r["depth"]), dtype=np.float32) / 255
            ng, nd = add_noise(gray, depth, rng, args.level)
            Image.fromarray((ng * 255).round().astype(np.uint8)).save(args.noisy / r["image"])
            Image.fromarray((nd * 255).round().astype(np.uint8)).save(args.noisy / r["depth"])
            scores["gray"].append(psnr(ng, gray))
            scores["depth"].append(psnr(nd, depth))
            out = dict(r)
            out["mask"] = (rel / r["mask"]).as_posix()
            out["clean_image"] = (rel / r["image"]).as_posix()
            out["clean_depth"] = (rel / r["depth"]).as_posix()
            out["noise_level"] = args.level
            writer.writerow(out)
            if (i + 1) % 500 == 0 or i + 1 == len(rows):
                print(f"{i + 1}/{len(rows)} images | {time.time() - t0:.0f}s")

    print(f"\nPSNR des images bruitées par rapport aux propres (plus haut = moins de bruit) :")
    print(f"  gris    : {np.mean(scores['gray']):.1f} dB")
    print(f"  hauteur : {np.mean(scores['depth']):.1f} dB")
    print(f"\n{len(rows)} images bruitées écrites dans {args.noisy}")


if __name__ == "__main__":
    main()
