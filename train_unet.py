"""
Volet 2D — Étape D : entraînement du U-Net -> checkpoints/best_unet.pth

Différences avec le train.py 3D :
  - loss = cross-entropy pondérée + Dice loss
      la Dice mesure le recouvrement prédiction/vérité PAR CLASSE : une petite
      pyramide de 0,6 % des pixels compte autant que le fond (80 %)
  - précision mixte (AMP, float16 sur GPU) : ~2x plus rapide, moitié moins de mémoire
  - deux mIoU : sur 6 classes (avec le fond) et sur les 5 FORMES seulement
      (le fond, facile et énorme, gonfle le premier ; c'est le second qui compte)

    python train_unet.py --renders renders_top --epochs 2          # essai
    python train_unet.py --renders renders_top --num-workers 4     # vue de dessus, gris + hauteur
    python train_unet.py --renders renders_top_512 --out checkpoints_top_512 --batch-size 8
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset2d import CLASS_NAMES, NUM_CLASSES, RENDERS, make_loaders, renders_dir
from unet import UNet, count_parameters

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
def dice_loss(logits, target, eps=1.0):
    """Soft Dice multi-classes : 1 - 2|A∩B| / (|A|+|B|), moyenné sur les classes."""
    probs = logits.float().softmax(dim=1)                                    # [B, K, H, W]
    onehot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float()      # [B, K, H, W]
    inter = (probs * onehot).sum(dim=(0, 2, 3))
    total = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    return 1 - ((2 * inter + eps) / (total + eps)).mean()


def update_confusion(conf, pred, target, k=NUM_CLASSES):
    idx = target.reshape(-1) * k + pred.reshape(-1)
    conf += torch.bincount(idx, minlength=k * k).reshape(k, k).cpu()
    return conf


def metrics(conf):
    conf = conf.double()
    tp = conf.diag()
    iou = tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)
    return {"oa": (tp.sum() / conf.sum()).item(), "iou": iou.numpy(),
            "miou_all": iou.mean().item(), "miou_shapes": iou[1:].mean().item()}


def run_epoch(model, loader, ce, device, optimizer=None, scaler=None, use_amp=False):
    train = optimizer is not None
    model.train(train)
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = ce(logits.float(), y) + dice_loss(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()      # AMP : on multiplie la loss pour éviter
                scaler.step(optimizer)             # que les petits gradients float16
                scaler.update()                    # ne tombent à zéro (underflow)
            total += loss.item() * x.size(0)
            n += x.size(0)
            conf = update_confusion(conf, logits.argmax(1), y)
    m = metrics(conf)
    m["loss"] = total / n
    return m, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32, help="largeur du U-Net")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--renders", default=RENDERS,
                    help="nom dans shapes-datasets/renders/ (ex. renders_top_512) ou chemin")
    ap.add_argument("--input", choices=["gray", "gray+depth"], default=None,
                    help="défaut : gray+depth si le rendu contient des cartes de hauteur")
    ap.add_argument("--out", type=Path, default=HERE / "checkpoints_top")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    args.out.mkdir(parents=True, exist_ok=True)

    args.renders = renders_dir(args.renders)
    loaders, stats = make_loaders(args.renders, args.batch_size, args.num_workers, args.input)
    in_channels = len(stats["mean"])
    model = UNet(in_channels, NUM_CLASSES, args.base).to(device)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(stats["weights"], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    config = {"in_channels": in_channels, "input": stats["input"],
              "renders": str(Path(args.renders).resolve()), "num_classes": NUM_CLASSES, "base": args.base,
              "class_names": CLASS_NAMES, "mean": stats["mean"], "std": stats["std"],
              "image_size": int(next(iter(loaders["val"]))[0].shape[-1])}
    print(f"entrée {stats['input']} ({in_channels} canaux) | device {device} | AMP {use_amp} | {count_parameters(model):,} paramètres | "
          f"train {len(loaders['train'].dataset)} / val {len(loaders['val'].dataset)} images\n")

    best, bad = -1.0, 0
    with open(args.out / "history_unet.csv", "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "lr", "train_loss", "val_loss", "val_oa", "val_miou_all",
                      "val_miou_shapes"] + [f"iou_{c}" for c in CLASS_NAMES])
        for epoch in range(1, args.epochs + 1):
            t0, lr = time.time(), optimizer.param_groups[0]["lr"]
            tr, _ = run_epoch(model, loaders["train"], ce, device, optimizer, scaler, use_amp)
            va, _ = run_epoch(model, loaders["val"], ce, device, use_amp=use_amp)
            scheduler.step()

            improved = va["miou_shapes"] > best
            if improved:
                best, bad = va["miou_shapes"], 0
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                            "best_miou_shapes": best, "config": config},
                           args.out / "best_unet.pth")
            else:
                bad += 1
            log.writerow([epoch, lr, tr["loss"], va["loss"], va["oa"], va["miou_all"],
                          va["miou_shapes"]] + list(va["iou"]))
            fh.flush()
            print(f"ep {epoch:3d} | lr {lr:.1e} | train loss {tr['loss']:.3f} | val loss {va['loss']:.3f} "
                  f"OA {va['oa']:.3f} mIoU formes {va['miou_shapes']:.3f} | "
                  f"{time.time() - t0:5.1f}s {'*' if improved else ''}")
            if bad >= args.patience:
                print(f"\nEarly stopping ({args.patience} époques sans progrès).")
                break

    # --- Test, une seule fois, avec le meilleur modèle ---------------------
    ckpt = torch.load(args.out / "best_unet.pth", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    te, conf = run_epoch(model, loaders["test"], ce, device, use_amp=use_amp)
    print(f"\n=== TEST (best_unet.pth, époque {ckpt['epoch']}) ===")
    print(f"OA {te['oa']:.4f} | mIoU 6 classes {te['miou_all']:.4f} | mIoU 5 formes {te['miou_shapes']:.4f}")
    for c, v in zip(CLASS_NAMES, te["iou"]):
        print(f"  IoU {c:<11}: {v:.4f}")
    pct = 100 * conf.double() / conf.sum(1, keepdim=True).clamp(min=1)
    print("\nMatrice de confusion (% par ligne ; lignes = vérité) :")
    print(" " * 12 + "".join(f"{c[:8]:>9}" for c in CLASS_NAMES))
    for i, c in enumerate(CLASS_NAMES):
        print(f"{c:<12}" + "".join(f"{v:9.2f}" for v in pct[i].tolist()))
    (args.out / "eval_test_unet.json").write_text(json.dumps({
        "oa": te["oa"], "miou_all": te["miou_all"], "miou_shapes": te["miou_shapes"],
        "iou": dict(zip(CLASS_NAMES, map(float, te["iou"]))), "confusion": conf.tolist()}, indent=1))


if __name__ == "__main__":
    main()
