import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_step(name: str, command: list[str], progress_path: Path, state: dict):
    state["current_step"] = name
    state["step_status"][name] = {"status": "running", "started_at": time.time(), "command": command}
    write_json(progress_path, state)

    started = time.time()
    result = subprocess.run(command, cwd=ROOT, check=True, text=True)
    elapsed = time.time() - started

    state["step_status"][name] = {"status": "completed", "elapsed_seconds": elapsed, "command": command}
    state["completed_steps"].append(name)
    write_json(progress_path, state)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/rexgroundingct_2d_repo"))
    parser.add_argument("--voxtell-model-dir", type=Path, default=Path("data/voxtell_ckpt/voxtell_v1.1"))
    parser.add_argument("--text-model", type=str, default="data/modelscope_models/Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--stage1-output", type=Path, default=Path("outputs/stage1_voxtell_baseline_subset50"))
    parser.add_argument("--proposal-output", type=Path, default=Path("outputs/stage1_voxtell_proposals_subset50"))
    parser.add_argument("--stage2-output", type=Path, default=Path("outputs/stage2_on_stage1_proposals_subset50"))
    parser.add_argument("--cluster-output", type=Path, default=Path("outputs/stage2_on_stage1_proposals_clustered_subset50"))
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/two_stage_subset50_summary.json"))
    parser.add_argument("--progress-json", type=Path, default=Path("outputs/two_stage_subset50_progress.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/stage2_stunet_full/best.pt"))
    parser.add_argument("--variant", default="STU-Net-S")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    python = sys.executable
    state = {
        "started_at": time.time(),
        "current_step": None,
        "current_case": None,
        "current_proposal": None,
        "last_updated_at": time.time(),
        "progress_detail": None,
        "completed_steps": [],
        "step_status": {},
        "artifacts": {
            "stage1_output": str(args.stage1_output),
            "proposal_output": str(args.proposal_output),
            "stage2_output": str(args.stage2_output),
            "cluster_output": str(args.cluster_output),
            "summary_json": str(args.summary_json),
        },
    }
    write_json(args.progress_json, state)

    run_step(
        "stage1_voxtell",
        [
            python,
            "scripts/run_stage1_voxtell_baseline.py",
            "--manifest", str(args.manifest),
            "--raw-root", str(args.raw_root),
            "--model-dir", str(args.voxtell_model_dir),
            "--text-model", args.text_model,
            "--output-root", str(args.stage1_output),
            "--device", args.device,
            "--progress-json", str(args.progress_json),
        ],
        args.progress_json,
        state,
    )

    run_step(
        "build_proposals",
        [
            python,
            "scripts/build_stage1_proposals.py",
            "--summary", str(args.stage1_output / "summary.json"),
            "--mask-root", str(args.stage1_output),
            "--output-root", str(args.proposal_output),
            "--connectivity", "26",
            "--min-component-voxels", "20",
            "--margin-x", "6",
            "--margin-y", "6",
            "--margin-z", "3",
            "--save-component-masks",
        ],
        args.progress_json,
        state,
    )

    run_step(
        "stage2_refine",
        [
            python,
            "scripts/run_stage2_on_stage1_proposals.py",
            "--proposal-manifest", str(args.proposal_output / "proposal_manifest.jsonl"),
            "--raw-root", str(args.raw_root),
            "--checkpoint", str(args.checkpoint),
            "--variant", args.variant,
            "--device", args.device,
            "--output-root", str(args.stage2_output),
            "--progress-json", str(args.progress_json),
        ],
        args.progress_json,
        state,
    )

    run_step(
        "cluster_dedup",
        [
            python,
            "scripts/cluster_stage1_stage2_proposals.py",
            "--manifest", str(args.stage2_output / "stage2_result_manifest.jsonl"),
            "--proposal-manifest", str(args.proposal_output / "proposal_manifest.jsonl"),
            "--mask-root", str(args.stage2_output),
            "--output-root", str(args.cluster_output),
            "--box-iou-threshold", "0.6",
            "--mask-iou-threshold", "0.5",
            "--min-foreground-voxels", "100",
        ],
        args.progress_json,
        state,
    )

    run_step(
        "summarize",
        [
            python,
            "scripts/summarize_two_stage_run.py",
            "--subset-manifest", str(args.manifest),
            "--stage1-summary", str(args.stage1_output / "summary.json"),
            "--proposal-manifest", str(args.proposal_output / "proposal_manifest.jsonl"),
            "--stage2-manifest", str(args.stage2_output / "stage2_result_manifest.jsonl"),
            "--cluster-summary", str(args.cluster_output / "cluster_summary.jsonl"),
            "--cluster-members", str(args.cluster_output / "cluster_members.jsonl"),
            "--output-json", str(args.summary_json),
        ],
        args.progress_json,
        state,
    )

    state["current_step"] = None
    state["finished_at"] = time.time()
    state["status"] = "completed"
    write_json(args.progress_json, state)


if __name__ == "__main__":
    main()
