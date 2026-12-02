"""
Volet 2D — Étape A : fabriquer des images 2D à partir des maillages.

Version 2 : par défaut, UNE photo par maillage, prise du DESSUS (--view top).
L'ancienne version (photos de biais, --view oblique --views 4) reste disponible.
Chaque vue donne 3 fichiers :

    images/<nom>_v<k>.png       ENTRÉE n°1 : rendu en niveaux de gris,
                                ombré, SANS couleurs de classe
    depth/<nom>_v<k>.png        ENTRÉE n°2 : carte de hauteur (depth map), clair =
                                proche de la caméra. Indispensable en vue de
                                dessus : un cube posé sur le pavé a le même gris
                                que le pavé, seule sa hauteur le trahit.
    masks/<nom>_v<k>.png        VÉRITÉ TERRAIN : 1 canal, valeur = classe du pixel
                                0 fond, 1 box, 2 cylinder, 3 sphere, 4 cube, 5 pyramid
    masks_color/<nom>_v<k>.png  le même masque avec les couleurs du matin
                                (vert, jaune, rose, orange, cyan) pour le regarder

+ index.csv : image, mask, maillage d'origine, vue, split (train/val/test).

Pourquoi l'image d'entrée est-elle en GRIS ? Si on donnait au réseau l'image
colorée, il lui suffirait de lire la couleur : la réponse serait dans la
question (fuite de données / data leakage). Les couleurs sont la RÉPONSE.

Le split reprend le split.json du nuage de points (--split-file) : toutes les
vues d'un même maillage vont dans la même pile, et un objet du test 3D est
aussi dans le test 2D.

Rendu : petit rasteriseur numpy (projection orthographique + z-buffer),
aucune dépendance en plus de numpy et Pillow.

    python render_views.py --out renders_top                  # train/val/test de shapes-datasets/meshes
    python render_views.py --size 512 --out renders_top_512
    python render_views.py --max-meshes 20 --out essai         # essai rapide
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from shapesgen import CLASS_COLORS_2D, CLASS_NAMES_2D, DATA_ROOT, load_or_make_split, read_ply, resolve

HERE = Path(__file__).resolve().parent
CLASS_NAMES = CLASS_NAMES_2D
MASK_COLORS = CLASS_COLORS_2D


# ---------------------------------------------------------------------------
# Caméra
# ---------------------------------------------------------------------------
def camera_rotation(azimuth, elevation):
    """Matrice monde -> caméra (rotation propre, déterminant +1).
    Axes caméra : x = droite, y = haut, z = vers la caméra (l'objet regarde -z)."""
    ca, sa, ce, se = np.cos(azimuth), np.sin(azimuth), np.cos(elevation), np.sin(elevation)
    eye = np.array([ce * ca, ce * sa, se])          # position (unitaire) de la caméra
    forward = -eye
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.stack([right, up, eye])               # lignes = axes caméra


# ---------------------------------------------------------------------------
# Rasterisation (z-buffer)
# ---------------------------------------------------------------------------
def rasterize(v2d, depth, faces, size):
    """Renvoie face_id [size, size] (indice du triangle visible, -1 = fond)
    et zbuf [size, size] (profondeur du point visible, inf = fond)."""
    zbuf = np.full((size, size), np.inf)
    face_id = np.full((size, size), -1, dtype=np.int64)
    tri = v2d[faces]                                  # [F, 3, 2] en pixels
    tz = depth[faces]                                 # [F, 3]
    lo = np.floor(tri.min(axis=1)).astype(int).clip(0, size - 1)
    hi = np.ceil(tri.max(axis=1)).astype(int).clip(0, size - 1)
    for f in range(len(faces)):
        x0, y0 = lo[f]
        x1, y1 = hi[f]
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = tri[f]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:                           # triangle vu par la tranche
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = w0 * tz[f, 0] + w1 * tz[f, 1] + w2 * tz[f, 2]
        zb = zbuf[y0:y1 + 1, x0:x1 + 1]
        closer = inside & (z < zb)
        zb[closer] = z[closer]
        face_id[y0:y1 + 1, x0:x1 + 1][closer] = f
    return face_id, zbuf


def top_rotation(azimuth):
    """Vue de DESSUS : la caméra regarde vers le bas (-Z). Seule liberté :
    une rotation dans le plan de l'image (azimuth), comme tourner une feuille."""
    c, s = np.cos(azimuth), np.sin(azimuth)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])   # det = +1


def render_view(vertices, faces, face_labels, rng, size=256, margin=0.08, view="top",
                rotate=False):
    """Une vue aléatoire -> (image en gris uint8 [H,W], masque de classes uint8 [H,W])."""
    if view == "top":
        az = rng.uniform(0, 2 * np.pi) if rotate else 0.0   # axes image = axes X/Y du pavé
        el = np.pi / 2
        R = top_rotation(az)
    else:                                             # "oblique" = version 1
        az = rng.uniform(0, 2 * np.pi)
        el = np.radians(rng.uniform(-60, 75))         # aussi par-dessous, parfois
        R = camera_rotation(az, el)

    center = vertices.mean(axis=0)
    v = (vertices - center) @ R.T                     # repère caméra
    zoom = rng.uniform(1.0, 1.15) if view == "top" else rng.uniform(1.0, 1.25)
    extent = np.abs(v[:, :2]).max() * (1 + margin) * zoom    # zoom aléatoire
    px = (v[:, 0] / extent * 0.5 + 0.5) * size
    py = (0.5 - v[:, 1] / extent * 0.5) * size        # y image vers le bas
    face_id, zbuf = rasterize(np.stack([px, py], axis=1), -v[:, 2], faces, size)  # profondeur = -z

    # Ombrage de Lambert : luminosité = cos(angle normale / lumière)
    a, b, c = (v[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if view == "top":   # lumière venant d'en haut, légèrement de biais pour voir les reliefs
        light = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 1.0])
    else:
        light = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.2, 0.8), 1.0])  # depuis la caméra
    light /= np.linalg.norm(light)
    shade = 0.25 + 0.75 * np.clip(n @ light, 0, 1)    # lumière ambiante + diffuse

    visible = face_id >= 0
    image = np.zeros((size, size), dtype=np.float64)
    image[visible] = shade[face_id[visible]]
    image = (image * 255).clip(0, 255).astype(np.uint8)

    # Carte de hauteur (depth map) : ce que mesurerait une caméra de profondeur.
    # Fond = 0 ; objet = 40..255 du point le plus loin au plus proche de la caméra.
    height = -zbuf                                     # plus grand = plus proche
    zmin, zmax = v[:, 2].min(), v[:, 2].max()
    depth = np.zeros((size, size), dtype=np.float64)
    depth[visible] = 40 + 215 * (height[visible] - zmin) / max(zmax - zmin, 1e-9)
    depth = depth.clip(0, 255).astype(np.uint8)

    mask = np.zeros((size, size), dtype=np.uint8)     # 0 = fond
    mask[visible] = face_labels[face_id[visible]] + 1  # classes du matin décalées de +1
    # Paramètres de caméra : permettent de revenir des pixels aux millimètres
    # (utilisés par shapes-recon pour reconstruire l'objet en 3D)
    cam = {"azimuth_deg": float(np.degrees(az)), "elevation_deg": float(np.degrees(el)),
           "center_x": float(center[0]), "center_y": float(center[1]), "center_z": float(center[2]),
           "extent_mm": float(extent), "zmin_mm": float(zmin), "zmax_mm": float(zmax), "size": size}
    return image, mask, depth, cam


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train",
                    help="maillages d'ENTRAÎNEMENT : nom dans shapes-datasets/meshes/ ou chemin")
    ap.add_argument("--val", default="val", help="maillages de VALIDATION")
    ap.add_argument("--test", default="test", help="maillages de TEST")
    ap.add_argument("--meshes", default=None,
                    help="un seul dossier, découpé au hasard (remplace --train/--val/--test)")
    ap.add_argument("--out", default="renders_top",
                    help="nom dans shapes-datasets/renders/ ou chemin")
    ap.add_argument("--view", choices=["top", "oblique"], default="top",
                    help="top = vue de dessus (v2) ; oblique = vues de biais (v1)")
    ap.add_argument("--views", type=int, default=1, help="vues par maillage")
    ap.add_argument("--rotate", action="store_true",
                    help="vue de dessus : rotation aléatoire dans le plan de l'image")
    ap.add_argument("--split-file", type=Path, default=None,
                    help="avec --meshes : split.json à utiliser (défaut : dans le dossier des maillages)")
    ap.add_argument("--size", type=int, default=256, help="taille des images (pixels)")
    ap.add_argument("--max-meshes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out = resolve(args.out, "renders")

    # Liste des (split, maillage, nom de l'image)
    jobs = []
    if args.meshes is None:
        # trois ensembles générés séparément : le split est donné par le dossier.
        # Les noms se répètent d'un dossier à l'autre (sample_0000 existe 3 fois),
        # on préfixe donc chaque image par son split.
        for split_name, folder in (("train", args.train), ("val", args.val), ("test", args.test)):
            folder = resolve(folder, "meshes")
            meshes = sorted(Path(folder).glob("*.ply"))[:args.max_meshes]
            if not meshes:
                raise SystemExit(f"Aucun .ply dans {folder}")
            jobs += [(split_name, m, f"{split_name}_{m.stem}") for m in meshes]
    else:
        # un seul dossier : même découpage que la partie 3D (créé s'il n'existe pas)
        args.meshes = resolve(args.meshes, "meshes")
        all_meshes = sorted(args.meshes.glob("*.ply"))
        if not all_meshes:
            raise SystemExit(f"Aucun .ply dans {args.meshes}")
        split = load_or_make_split(args.split_file or args.meshes / "split.json",
                                   [m.stem for m in all_meshes])
        split_of = {n: s for s in ("train", "val", "test") for n in split[s]}
        jobs = [(split_of.get(m.stem, "train"), m, m.stem) for m in all_meshes[:args.max_meshes]]

    for sub in ("images", "depth", "masks", "masks_color"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    pixel_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    t0 = time.time()

    with open(args.out / "index.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        cam_cols = ["azimuth_deg", "elevation_deg", "center_x", "center_y", "center_z",
                    "extent_mm", "zmin_mm", "zmax_mm", "size"]
        writer.writerow(["image", "depth", "mask", "mesh", "view", "split"] + cam_cols)
        for i, (split_name, path, stem) in enumerate(jobs):
            vertices, faces, labels = read_ply(path)
            if labels is None:
                raise SystemExit(f"{path.name} n'a pas de labels (utiliser labelled_data)")
            for k in range(args.views):
                image, mask, depth, cam = render_view(vertices, faces, labels, rng, args.size,
                                               view=args.view, rotate=args.rotate or k > 0)
                name = f"{stem}_v{k}.png"
                Image.fromarray(image).save(args.out / "images" / name)
                Image.fromarray(depth).save(args.out / "depth" / name)
                Image.fromarray(mask).save(args.out / "masks" / name)
                Image.fromarray(MASK_COLORS[mask]).save(args.out / "masks_color" / name)
                pixel_counts += np.bincount(mask.ravel(), minlength=len(CLASS_NAMES))
                try:      # chemin du maillage relatif au dossier des données (portable)
                    mesh_ref = Path(path).resolve().relative_to(DATA_ROOT.resolve()).as_posix()
                except ValueError:
                    mesh_ref = str(Path(path).resolve())
                writer.writerow([f"images/{name}", f"depth/{name}", f"masks/{name}", mesh_ref, k,
                                 split_name] + [cam[c] for c in cam_cols])
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                dt = time.time() - t0
                print(f"{i + 1}/{len(jobs)} maillages | {dt:.0f}s "
                      f"(~{dt / (i + 1) * (len(jobs) - i - 1):.0f}s restantes)")

    pct = 100 * pixel_counts / pixel_counts.sum()
    fg = pixel_counts[1:].sum()
    print("\nRépartition des pixels :")
    for c, p, n in zip(CLASS_NAMES, pct, pixel_counts):
        extra = f"  ({100 * n / fg:.1f} % de l'objet)" if c != "background" else ""
        print(f"  {c:<11}{p:6.1f} %{extra}")
    counts = {s: sum(1 for j in jobs if j[0] == s) * args.views for s in ("train", "val", "test")}
    print(f"\n{len(jobs) * args.views} vues écrites dans {args.out} "
          f"(train {counts['train']} / val {counts['val']} / test {counts['test']})")


if __name__ == "__main__":
    main()
