import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.rex_component_roi_dataset import ReXComponentROIDataset
from models.stunet_medim import create_stunet_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_2d_components/components_manifest.jsonl"),
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_repo"),
    )
    parser.add_argument(
        "--component-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_components"),
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--patch-x", type=int, default=64)
    parser.add_argument("--patch-y", type=int, default=64)
    parser.add_argument("--patch-z", type=int, default=32)
    parser.add_argument("--roi-mx", type=int, default=4)
    parser.add_argument("--roi-my", type=int, default=4)
    parser.add_argument("--roi-mz", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    patch_size = (args.patch_x, args.patch_y, args.patch_z)
    roi_margin = (args.roi_mx, args.roi_my, args.roi_mz)

    dataset = ReXComponentROIDataset(
        manifest_path=args.manifest,
        image_root=args.image_root,
        component_root=args.component_root,
        split=None,
        patch_size_xyz=patch_size,
        roi_margin_xyz=roi_margin,
        intensity_clip=(-1000.0, 400.0),
        normalize=True,
        tensor_order="zyx",
    )
    sample = dataset[args.sample_index]

    print("sample_id:", sample["id"])
    print("image_path:", sample["image_path"])
    print("component_mask_path:", sample["component_mask_path"])
    print("image_shape:", tuple(sample["image"].shape))
    print("mask_shape:", tuple(sample["mask"].shape))
    print("mask_sum:", float(sample["mask"].sum().item()))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = create_stunet_model(variant="STU-Net-S", pretrained_dataset="TotalSegmentator", out_channels=2)
    model = model.to(device)
    model.eval()

    x = sample["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                y = model(x)
            peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
            print("cuda_peak_memory_gib:", round(peak_gib, 3))
        else:
            y = model(x)

    print("output_shape:", tuple(y.shape))


if __name__ == "__main__":
    main()
