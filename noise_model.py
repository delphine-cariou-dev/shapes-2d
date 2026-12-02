"""
Modèle de bruit de capteur pour les vues de dessus (version 3 du volet images).

On simule ce que donneraient une vraie caméra et un vrai capteur de profondeur :

Image grise (caméra) :
  - bruit de lecture (read noise)   : gaussien, partout, même sur le fond
  - bruit de photons (shot noise)   : plus fort là où c'est clair (variance ∝ intensité)
  - variation de gain               : image un peu plus claire ou plus sombre
  - pixels morts / chauds           : quelques pixels noirs ou blancs (salt & pepper)

Carte de hauteur (capteur de profondeur) :
  - bruit gaussien de mesure sur l'objet
  - trous (données manquantes)      : petites taches où le capteur ne mesure rien (= 0)
  - pixels perdus aux bords         : là où la hauteur saute (arêtes), le capteur décroche
  - quantification                  : le capteur ne mesure que des paliers

Toutes les fonctions travaillent sur des tableaux float dans [0, 1].
`level` règle l'intensité globale (1.0 = défaut, 2.0 = deux fois plus de bruit).
"""

import numpy as np


def add_gray_noise(gray, rng, level=1.0):
    g = gray * rng.uniform(0.9, 1.1)                                     # gain
    shot = rng.uniform(0.001, 0.004) * level
    g = g + rng.normal(size=g.shape) * np.sqrt(shot * np.clip(g, 0, 1))  # photons
    g = g + rng.normal(scale=rng.uniform(0.01, 0.04) * level, size=g.shape)  # lecture
    p = rng.uniform(0.0, 0.003) * level                                  # pixels morts/chauds
    sp = rng.random(g.shape)
    g[sp < p / 2] = 0.0
    g[sp > 1 - p / 2] = 1.0
    return np.clip(g, 0, 1).astype(np.float32)


def _disk_holes(shape, mask, rng, n_holes, r_max):
    """Petites taches (disques) de données manquantes, centrées sur l'objet."""
    holes = np.zeros(shape, dtype=bool)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or n_holes == 0:
        return holes
    idx = rng.choice(len(xs), size=min(n_holes, len(xs)), replace=False)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    for cy, cx in zip(ys[idx], xs[idx]):
        r = rng.uniform(1.0, r_max)
        holes |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return holes


def add_depth_noise(depth, rng, level=1.0):
    d = depth.astype(np.float32).copy()
    obj = d > 0
    # 1) bruit de mesure, seulement là où il y a un objet
    d[obj] += rng.normal(scale=rng.uniform(0.005, 0.02) * level, size=obj.sum())
    # 2) quantification (paliers)
    step = 2.0 / 255
    d[obj] = np.round(d[obj] / step) * step
    # 3) décrochage aux arêtes : là où la hauteur saute entre deux pixels voisins
    jump = np.zeros_like(obj)
    jump[:, 1:] |= np.abs(np.diff(depth, axis=1)) > 0.05
    jump[1:, :] |= np.abs(np.diff(depth, axis=0)) > 0.05
    d[jump & (rng.random(d.shape) < 0.5 * min(level, 2.0))] = 0.0
    # 4) trous : petites zones sans mesure
    n_holes = int(rng.integers(5, 30) * level)
    d[_disk_holes(d.shape, obj, rng, n_holes, r_max=4.0)] = 0.0
    return np.clip(d, 0, 1).astype(np.float32)


def add_noise(gray, depth, rng, level=1.0):
    """-> (gris bruité, hauteur bruitée), float32 dans [0, 1]."""
    return add_gray_noise(gray, rng, level), add_depth_noise(depth, rng, level)


def psnr(a, b):
    """Peak Signal-to-Noise Ratio en dB (valeurs dans [0, 1]) : plus c'est haut, mieux c'est."""
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
