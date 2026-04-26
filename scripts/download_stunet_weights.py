import argparse
import os
from pathlib import Path

import medim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["STU-Net-S", "STU-Net-B"], default="STU-Net-S")
    parser.add_argument("--dataset", default="TotalSegmentator")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("data/medim_ckpt"))
    args = parser.parse_args()

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MEDIM_CKPT_DIR"] = str(args.ckpt_dir.resolve())

    # MedIM downloads on model creation when dataset=... is provided.
    _ = medim.create_model(args.variant, dataset=args.dataset)
    print(f"downloaded_or_cached variant={args.variant} dataset={args.dataset} ckpt_dir={args.ckpt_dir.resolve()}")


if __name__ == "__main__":
    main()
