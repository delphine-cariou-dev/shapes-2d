# shapes-2d

Segmentation d'images en **vue de dessus** : un U-Net donne à chaque pixel le nom de sa forme,
à partir de l'image grise et de la carte de hauteur. Puis bruit de capteur simulé et débruitage.

Dépend de `shapes-datagen` (`shapesgen`) ; lit les maillages et écrit les rendus dans
`../shapes-datasets` (`meshes/`, `renders/`).

## Installation

```bash
conda activate ml-practice
pip install -r requirements.txt
```

## Pipeline

```bash
python render_views.py --out renders_top_512 --size 512
python dataset2d.py --renders renders_top_512
python train_unet.py --renders renders_top_512 --out checkpoints_top_512 --num-workers 4 --batch-size 8
python visualize_unet.py --ckpt checkpoints_top_512/best_unet.pth
```

Bruit et débruitage :

```bash
python add_noise.py renders_top_512 renders_top_512_noisy
python train_denoiser.py renders_top_512_noisy --num-workers 4 --batch-size 8
python eval_pipeline.py renders_top_512_noisy --seg checkpoints_top_512/best_unet.pth --denoiser checkpoints_denoise_renders_top_512_noisy/best_denoiser.pth
```

`render_views.py` lit par défaut `meshes/train`, `meshes/val`, `meshes/test` et enregistre
dans `index.csv` les paramètres de caméra (utilisés par `shapes-recon`).

## Contenu

| Fichier | Rôle |
| --- | --- |
| `render_views.py` | rendu vue de dessus : gris, hauteur, masque, masque coloré |
| `dataset2d.py` | Dataset, normalisation, augmentation 2D |
| `unet.py` | U-Net |
| `train_unet.py` / `visualize_unet.py` | segmentation : entraînement, planches d'erreurs |
| `noise_model.py` / `add_noise.py` | bruit de caméra et de capteur de profondeur |
| `train_denoiser.py` | débruiteur (U-Net résiduel, loss L1, PSNR) |
| `eval_pipeline.py` | segmentation sur images propres / bruitées / débruitées |

## Résultats (test, mIoU des 5 formes)

| Version | 256 px | 512 px |
| --- | --- | --- |
| Vue de dessus, gris + hauteur, propre | 0,9998 | 0,9989 |
| Images bruitées | 0,307 | 0,202 |
| Images débruitées | 0,920 | 0,966 |
