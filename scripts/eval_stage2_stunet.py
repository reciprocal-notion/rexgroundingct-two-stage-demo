import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.rex_stage2_roi_patch_dataset import ReXStage2ROIPatchDataset
from models.stunet_medim import create_stunet_model
from scripts.train_stage2_stunet import batch_segmentation_metrics, dice_loss_from_logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/rexgroundingct_stage2_roi/roi_manifest.jsonl"))
    parser.add_argument("--data-root", type=Path, default=Path("data/rexgroundingct_stage2_roi"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/stage2_stunet_full/best.pt"))
    parser.add_argument("--variant", choices=["STU-Net-S", "STU-Net-B"], default="STU-Net-S")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-path", type=Path, default=Path("outputs/stage2_stunet_full/eval_val_best.json"))
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset = ReXStage2ROIPatchDataset(
        manifest_path=args.manifest,
        data_root=args.data_root,
        split=args.split,
        intensity_clip=(-1000.0, 400.0),
        normalize=True,
        tensor_order="zyx",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = create_stunet_model(variant=args.variant, pretrained_dataset="TotalSegmentator", out_channels=2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    losses = []
    ce_values = []
    dice_losses = []
    dice_scores = []
    iou_scores = []
    recall_scores = []
    precision_scores = []

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
                ce = F.cross_entropy(logits, y)
                dice_loss = dice_loss_from_logits(logits, y)
                loss = ce + dice_loss
            metrics = batch_segmentation_metrics(logits, y)
            losses.append(float(loss.item()))
            ce_values.append(float(ce.item()))
            dice_losses.append(float(dice_loss.item()))
            dice_scores.append(metrics["dice"])
            iou_scores.append(metrics["iou"])
            recall_scores.append(metrics["recall"])
            precision_scores.append(metrics["precision"])

    result = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "samples": len(dataset),
        "loss": sum(losses) / max(len(losses), 1),
        "ce": sum(ce_values) / max(len(ce_values), 1),
        "dice_loss": sum(dice_losses) / max(len(dice_losses), 1),
        "dice": sum(dice_scores) / max(len(dice_scores), 1),
        "iou": sum(iou_scores) / max(len(iou_scores), 1),
        "recall": sum(recall_scores) / max(len(recall_scores), 1),
        "precision": sum(precision_scores) / max(len(precision_scores), 1),
    }
    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    args.save_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
