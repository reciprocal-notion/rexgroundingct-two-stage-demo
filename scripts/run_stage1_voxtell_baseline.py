import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient


VOXTELL_VENDOR = Path("third_party/voxtell_pkg/voxtell_wheel")
if str(VOXTELL_VENDOR.resolve()) not in sys.path:
    sys.path.insert(0, str(VOXTELL_VENDOR.resolve()))

from voxtell.inference.predictor import VoxTellPredictor  # noqa: E402
from voxtell.utils.text_embedding import last_token_pool, wrap_with_instruction  # noqa: E402


class ProjectVoxTellPredictor(VoxTellPredictor):
    """
    Project-specific predictor wrapper.

    Key difference from the stock VoxTell predictor:
    - keep the text encoder on CPU to reduce GPU memory pressure
    - keep the segmentation network on the requested inference device
    """

    @torch.inference_mode()
    def embed_text_prompts(self, text_prompts):
        if isinstance(text_prompts, str):
            text_prompts = [text_prompts]
        n_prompts = len(text_prompts)

        text_prompts = wrap_with_instruction(text_prompts)
        text_tokens = self.tokenizer(
            text_prompts,
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )
        text_tokens = {k: v.to("cpu") for k, v in text_tokens.items()}
        self.text_backbone = self.text_backbone.to("cpu")
        text_embed = self.text_backbone(**text_tokens)
        embeddings = last_token_pool(text_embed.last_hidden_state, text_tokens["attention_mask"])
        embeddings = embeddings.view(1, n_prompts, -1)
        return embeddings.to(self.device)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def update_progress(
    progress_path: Path | None,
    *,
    current_step: str,
    total_cases: int,
    processed_cases: int,
    current_case: str | None,
    step_started_at: float,
    phase: str | None = None,
):
    if progress_path is None:
        return
    payload = load_json(progress_path)
    now = time.time()
    elapsed = max(now - step_started_at, 1e-6)
    eta = None
    if processed_cases > 0 and processed_cases < total_cases:
        eta = (elapsed / processed_cases) * (total_cases - processed_cases)
    payload["current_step"] = current_step
    payload["last_updated_at"] = now
    payload["current_case"] = current_case
    payload["progress_detail"] = {
        "unit": "case",
        "processed": processed_cases,
        "total": total_cases,
        "eta_seconds": eta,
        "elapsed_seconds_in_step": elapsed,
        "phase": phase,
    }
    write_json(progress_path, payload)


def build_case_rows(manifest_rows, limit_cases: int | None):
    grouped = {}
    for row in manifest_rows:
        grouped.setdefault(row["image"], []).append(row)
    items = sorted(grouped.items(), key=lambda kv: kv[0])
    if limit_cases is not None:
        items = items[:limit_cases]
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl"),
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_repo"),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("data/voxtell_ckpt/voxtell_v1.1"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/stage1_voxtell_baseline"),
    )
    parser.add_argument(
        "--text-model",
        type=str,
        default="Qwen/Qwen3-Embedding-4B",
        help="Hugging Face or local path for the text embedding model.",
    )
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--progress-json", type=Path, default=None)
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    case_items = build_case_rows(rows, args.limit_cases)
    args.output_root.mkdir(parents=True, exist_ok=True)

    step_started_at = time.time()
    update_progress(
        args.progress_json,
        current_step="stage1_voxtell",
        total_cases=len(case_items),
        processed_cases=0,
        current_case=None,
        step_started_at=step_started_at,
        phase="initializing_models",
    )

    predictor = ProjectVoxTellPredictor(
        model_dir=str(args.model_dir),
        device=torch.device(args.device if torch.cuda.is_available() else "cpu"),
        text_encoding_model=args.text_model,
    )

    summary_rows = []
    update_progress(
        args.progress_json,
        current_step="stage1_voxtell",
        total_cases=len(case_items),
        processed_cases=0,
        current_case=None,
        step_started_at=step_started_at,
        phase="running_inference",
    )

    for case_idx, (image_rel_path, case_rows) in enumerate(case_items, start=1):
        update_progress(
            args.progress_json,
            current_step="stage1_voxtell",
            total_cases=len(case_items),
            processed_cases=case_idx - 1,
            current_case=image_rel_path,
            step_started_at=step_started_at,
            phase="running_inference",
        )
        image_path = args.raw_root / image_rel_path
        if not image_path.exists():
            raise FileNotFoundError(f"missing image: {image_path}")

        reader_writer = NibabelIOWithReorient()
        img, props = reader_writer.read_images([str(image_path)])
        prompts = [row["prompt"] for row in case_rows]
        predictions = predictor.predict_single_image(img, prompts)

        case_slug = Path(image_rel_path).stem.replace(".nii", "")
        case_dir = args.output_root / case_slug
        case_dir.mkdir(parents=True, exist_ok=True)

        case_summary = {
            "image": image_rel_path.replace("\\", "/"),
            "num_prompts": len(prompts),
            "predictions": [],
        }

        for idx, row in enumerate(case_rows):
            prompt_slug = row["id"]
            mask_rel = Path(case_slug) / f"{prompt_slug}_voxtell_mask.nii.gz"
            mask_abs = args.output_root / mask_rel
            mask_abs.parent.mkdir(parents=True, exist_ok=True)
            reader_writer.write_seg(predictions[idx].astype(np.uint8), str(mask_abs), props)

            pred_voxels = int(predictions[idx].sum())
            case_summary["predictions"].append(
                {
                    "id": row["id"],
                    "prompt": row["prompt"],
                    "split": row["split"],
                    "mask_path": str(mask_rel).replace("\\", "/"),
                    "pred_voxel_count": pred_voxels,
                    "entity_count": row.get("entity_count"),
                    "source_label": row.get("label"),
                    "mask_axis_order": "xyz",
                }
            )

        summary_rows.append(case_summary)
        print(
            f"[{case_idx}/{len(case_items)}] image={image_rel_path} "
            f"prompts={len(prompts)} saved_dir={case_dir}"
        )
        update_progress(
            args.progress_json,
            current_step="stage1_voxtell",
            total_cases=len(case_items),
            processed_cases=case_idx,
            current_case=image_rel_path,
            step_started_at=step_started_at,
            phase="running_inference",
        )

    summary_path = args.output_root / "summary.json"
    summary_path.write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary_path.resolve())


if __name__ == "__main__":
    main()
