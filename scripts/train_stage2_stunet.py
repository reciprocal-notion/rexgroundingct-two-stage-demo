import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.rex_stage2_roi_patch_dataset import ReXStage2ROIPatchDataset
from models.stunet_medim import create_stunet_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6):
    probs = torch.softmax(logits, dim=1)[:, 1]
    targets = targets.float()
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (denom + eps)
    return 1 - dice.mean()


def batch_segmentation_metrics(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6):
    preds = torch.argmax(logits, dim=1)
    preds = preds.float()
    targets = targets.float()

    intersection = (preds * targets).sum(dim=(1, 2, 3))
    pred_sum = preds.sum(dim=(1, 2, 3))
    target_sum = targets.sum(dim=(1, 2, 3))
    union = pred_sum + target_sum - intersection

    dice = (2 * intersection + eps) / (pred_sum + target_sum + eps)
    iou = (intersection + eps) / (union + eps)
    recall = (intersection + eps) / (target_sum + eps)
    precision = (intersection + eps) / (pred_sum + eps)

    return {
        "dice": float(dice.mean().item()),
        "iou": float(iou.mean().item()),
        "recall": float(recall.mean().item()),
        "precision": float(precision.mean().item()),
    }


def build_loader(manifest: Path, data_root: Path, split: str, batch_size: int, num_workers: int):
    dataset = ReXStage2ROIPatchDataset(
        manifest_path=manifest,
        data_root=data_root,
        split=split,
        intensity_clip=(-1000.0, 400.0),
        normalize=True,
        tensor_order="zyx",
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return dataset, loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/rexgroundingct_stage2_roi/roi_manifest.jsonl"))
    parser.add_argument("--data-root", type=Path, default=Path("data/rexgroundingct_stage2_roi"))
    parser.add_argument("--variant", choices=["STU-Net-S", "STU-Net-B"], default="STU-Net-S")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--max-val-steps", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/stage2_stunet"))
    parser.add_argument("--resume-from", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_dataset, train_loader = build_loader(args.manifest, args.data_root, "train", args.batch_size, args.num_workers)
    val_dataset, val_loader = build_loader(args.manifest, args.data_root, "val", args.batch_size, args.num_workers)

    print(f"train_samples: {len(train_dataset)}")
    print(f"val_samples: {len(val_dataset)}")

    model = create_stunet_model(variant=args.variant, pretrained_dataset="TotalSegmentator", out_channels=2)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.save_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.save_dir / "metrics_history.json"
    history = []
    best_val_dice = -1.0
    best_val_recall = -1.0
    start_epoch = 1

    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if history:
            best_val_dice = max(item["val_dice"] for item in history)
            best_val_recall = max(item["val_recall"] for item in history)

    if args.resume_from is not None:
        resume_checkpoint = torch.load(args.resume_from, map_location="cpu")
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer_state = resume_checkpoint.get("optimizer_state_dict")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        scaler_state = resume_checkpoint.get("scaler_state_dict")
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        checkpoint_variant = resume_checkpoint.get("variant")
        if checkpoint_variant is not None and checkpoint_variant != args.variant:
            print(
                f"warning: resume checkpoint variant={checkpoint_variant} "
                f"but current run variant={args.variant}"
            )
        print(f"resuming from {args.resume_from} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.time()
        model.train()
        train_losses = []
        train_ce_values = []
        train_dice_losses = []
        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
                ce = F.cross_entropy(logits, y)
                dice = dice_loss_from_logits(logits, y)
                loss = ce + dice

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(float(loss.item()))
            train_ce_values.append(float(ce.item()))
            train_dice_losses.append(float(dice.item()))
            if step == 1 or step % args.log_interval == 0:
                print(
                    f"epoch={epoch} step={step} "
                    f"loss={loss.item():.4f} ce={ce.item():.4f} dice_loss={dice.item():.4f} "
                    f"batch_shape={tuple(x.shape)}"
                )

            if args.smoke and step >= 1:
                break
            if args.max_train_steps is not None and step >= args.max_train_steps:
                break

        model.eval()
        val_losses = []
        val_ce_values = []
        val_dice_losses = []
        val_dice_scores = []
        val_iou_scores = []
        val_recall_scores = []
        val_precision_scores = []
        with torch.no_grad():
            for step, batch in enumerate(val_loader, start=1):
                x = batch["image"].to(device, non_blocking=True)
                y = batch["mask"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits = model(x)
                    ce = F.cross_entropy(logits, y)
                    dice = dice_loss_from_logits(logits, y)
                    loss = ce + dice
                val_losses.append(float(loss.item()))
                val_ce_values.append(float(ce.item()))
                val_dice_losses.append(float(dice.item()))
                metrics = batch_segmentation_metrics(logits, y)
                val_dice_scores.append(metrics["dice"])
                val_iou_scores.append(metrics["iou"])
                val_recall_scores.append(metrics["recall"])
                val_precision_scores.append(metrics["precision"])
                if step == 1 or step % args.log_interval == 0:
                    print(
                        f"val_step={step} loss={loss.item():.4f} "
                        f"dice={metrics['dice']:.4f} iou={metrics['iou']:.4f}"
                    )
                if args.smoke or (args.max_val_steps is not None and step >= args.max_val_steps):
                    break

        train_mean = sum(train_losses) / max(len(train_losses), 1)
        val_mean = sum(val_losses) / max(len(val_losses), 1)
        train_ce_mean = sum(train_ce_values) / max(len(train_ce_values), 1)
        train_dice_loss_mean = sum(train_dice_losses) / max(len(train_dice_losses), 1)
        val_ce_mean = sum(val_ce_values) / max(len(val_ce_values), 1)
        val_dice_loss_mean = sum(val_dice_losses) / max(len(val_dice_losses), 1)
        val_dice_mean = sum(val_dice_scores) / max(len(val_dice_scores), 1)
        val_iou_mean = sum(val_iou_scores) / max(len(val_iou_scores), 1)
        val_recall_mean = sum(val_recall_scores) / max(len(val_recall_scores), 1)
        val_precision_mean = sum(val_precision_scores) / max(len(val_precision_scores), 1)
        checkpoint = args.save_dir / f"epoch_{epoch:03d}.pt"
        epoch_summary = {
            "epoch": epoch,
            "elapsed_seconds": time.time() - epoch_started,
            "train_loss": train_mean,
            "train_ce": train_ce_mean,
            "train_dice_loss": train_dice_loss_mean,
            "val_loss": val_mean,
            "val_ce": val_ce_mean,
            "val_dice_loss": val_dice_loss_mean,
            "val_dice": val_dice_mean,
            "val_iou": val_iou_mean,
            "val_recall": val_recall_mean,
            "val_precision": val_precision_mean,
            "checkpoint": str(checkpoint),
        }
        checkpoint_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "train_loss": train_mean,
            "val_loss": val_mean,
            "val_dice": val_dice_mean,
            "val_recall": val_recall_mean,
            "val_precision": val_precision_mean,
            "metrics": epoch_summary,
            "variant": args.variant,
        }
        torch.save(checkpoint_payload, checkpoint)
        history.append(epoch_summary)
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"epoch={epoch} "
            f"train_loss={train_mean:.4f} val_loss={val_mean:.4f} "
            f"val_dice={val_dice_mean:.4f} val_iou={val_iou_mean:.4f} "
            f"val_recall={val_recall_mean:.4f} val_precision={val_precision_mean:.4f} "
            f"saved={checkpoint}"
        )

        if val_dice_mean > best_val_dice:
            best_val_dice = val_dice_mean
            best_path = args.save_dir / "best.pt"
            torch.save(checkpoint_payload, best_path)
            print(f"best checkpoint updated: {best_path}")

        if val_recall_mean > best_val_recall:
            best_val_recall = val_recall_mean
            best_recall_path = args.save_dir / "best_recall.pt"
            torch.save(checkpoint_payload, best_recall_path)
            print(f"best recall checkpoint updated: {best_recall_path}")

        latest_path = args.save_dir / "latest.pt"
        torch.save(checkpoint_payload, latest_path)

        if args.smoke:
            break


if __name__ == "__main__":
    main()
