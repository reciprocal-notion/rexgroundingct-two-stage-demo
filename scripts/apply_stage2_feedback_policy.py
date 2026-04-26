from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def lesion_hint(prompt: str) -> str:
    p = prompt.lower()
    if "mass" in p:
        return "mass"
    if any(k in p for k in ["consolidation", "patchy", "opacity", "opacities", "density", "densities"]):
        return "patchy_consolidation"
    if any(k in p for k in ["cavity", "cavitary", "cyst"]):
        return "cavitary_cyst"
    if any(k in p for k in ["multiple", "bilateral", "both lungs", "nodules", "lesions"]):
        return "multi_nodule_or_multi_lesion"
    if any(k in p for k in ["nodule", "nodular"]):
        return "single_nodule"
    return "other"


def stage2_to_stage1_size_ratio(row: dict) -> float | None:
    stage1_voxels = row["stage1"]["pred_voxels"]
    if stage1_voxels <= 0 or not row.get("best_stage2"):
        return None
    return float(row["best_stage2"]["pred_voxels"] / stage1_voxels)


def is_suspected_small_target_overseg(row: dict, verifier: dict) -> bool:
    """Detect the common strong-degradation pattern: Stage 2 expands a small Stage 1 mask."""
    ratio = stage2_to_stage1_size_ratio(row)
    if ratio is None:
        return False
    stage1_voxels = row["stage1"]["pred_voxels"]
    stage2_voxels = row["best_stage2"]["pred_voxels"]
    fg_ratio = verifier.get("foreground_ratio", 0.0)
    touches_border = verifier.get("touches_border", False)

    return (
        not touches_border
        and stage1_voxels <= 5000
        and stage2_voxels <= 20000
        and ratio >= 1.75
        and fg_ratio <= 0.02
    )


def is_suspected_empty_or_tiny_false_positive(verifier: dict) -> bool:
    return verifier.get("foreground_voxels", 0) < 64 or verifier.get("foreground_ratio", 0.0) < 1e-5


def decide_feedback(row: dict, verifier: dict, enable_overseg_fallback: bool) -> tuple[str, list[str]]:
    if not row.get("best_stage2"):
        return "no_stage2", ["no_stage2_result"]

    reasons = []
    if is_suspected_empty_or_tiny_false_positive(verifier):
        reasons.append("stage2_empty_or_tiny")
        return "fallback_stage1", reasons

    if verifier.get("touches_border", False):
        reasons.append("stage2_touches_roi_border")
        return "needs_expand_rerun", reasons

    if is_suspected_small_target_overseg(row, verifier):
        reasons.append("stage2_small_target_overseg")
        if enable_overseg_fallback:
            return "fallback_stage1", reasons
        return "possible_overseg_review", reasons

    return "accept_stage2", ["stage2_verifier_ok"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=Path, default=Path("outputs/eval_two_stage_pipeline_subset50_fixed_full.json"))
    parser.add_argument(
        "--stage2-manifest",
        type=Path,
        default=Path("outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage2_feedback_policy_subset50"))
    parser.add_argument("--degradation-threshold", type=float, default=-0.05)
    parser.add_argument(
        "--enable-overseg-fallback",
        action="store_true",
        help="Turn suspected small-target oversegmentation flags into automatic Stage 1 fallback.",
    )
    args = parser.parse_args()

    payload = load_json(args.eval_json)
    stage2_by_proposal = {row["proposal_id"]: row for row in load_jsonl(args.stage2_manifest)}

    decisions = []
    policy_dices = []
    baseline_stage2_dices = []
    stage1_dices = []
    flagged_degradation = 0
    total_degradation = 0
    avoided_degradation = 0
    missed_degradation = 0
    false_fallback_or_rerun = 0

    for row in payload["per_prompt"]:
        best_stage2 = row.get("best_stage2")
        verifier = {}
        if best_stage2:
            verifier = stage2_by_proposal.get(best_stage2["proposal_id"], {}).get("verifier", {})

        action, reasons = decide_feedback(row, verifier, args.enable_overseg_fallback)
        stage1_dice = row["stage1"]["dice"]
        stage2_dice = best_stage2["dice"] if best_stage2 else 0.0
        delta = stage2_dice - stage1_dice

        # Replay score: expand-rerun is only flagged in this script, not executed.
        if action == "fallback_stage1":
            policy_dice = stage1_dice
        elif action == "no_stage2":
            policy_dice = stage1_dice
        else:
            policy_dice = stage2_dice

        is_degradation = delta <= args.degradation_threshold
        if is_degradation:
            total_degradation += 1
            if action in {"fallback_stage1", "needs_expand_rerun", "possible_overseg_review"}:
                flagged_degradation += 1
            else:
                missed_degradation += 1

        if action == "fallback_stage1" and stage1_dice > stage2_dice:
            avoided_degradation += 1
        if action in {"fallback_stage1", "needs_expand_rerun", "possible_overseg_review"} and not is_degradation:
            false_fallback_or_rerun += 1

        ratio = stage2_to_stage1_size_ratio(row)
        decision = {
            "id": row["id"],
            "image": row["image"],
            "prompt": row["prompt"],
            "lesion_hint": lesion_hint(row["prompt"]),
            "action": action,
            "reasons": "|".join(reasons),
            "stage1_dice": stage1_dice,
            "stage2_dice": stage2_dice,
            "policy_replay_dice": policy_dice,
            "delta_stage2_minus_stage1": delta,
            "proposal_hit": row["proposal"]["proposal_recall"],
            "best_gt_coverage": row["proposal"].get("best_gt_coverage", 0.0),
            "stage2_proposal_gt_coverage": best_stage2.get("proposal_gt_coverage", 0.0) if best_stage2 else 0.0,
            "stage1_pred_voxels": row["stage1"]["pred_voxels"],
            "stage2_pred_voxels": best_stage2["pred_voxels"] if best_stage2 else 0,
            "stage2_to_stage1_pred_voxel_ratio": ratio,
            "stage2_foreground_voxels": verifier.get("foreground_voxels"),
            "stage2_foreground_ratio": verifier.get("foreground_ratio"),
            "stage2_touches_border": verifier.get("touches_border"),
            "stage2_num_components": verifier.get("num_components"),
            "stage2_largest_component_ratio": verifier.get("largest_component_ratio"),
            "best_stage2_proposal_id": best_stage2["proposal_id"] if best_stage2 else None,
        }
        decisions.append(decision)
        policy_dices.append(policy_dice)
        baseline_stage2_dices.append(stage2_dice)
        stage1_dices.append(stage1_dice)

    action_counter = Counter(d["action"] for d in decisions)
    reason_counter = Counter()
    lesion_action_counter = Counter()
    for d in decisions:
        for reason in d["reasons"].split("|"):
            reason_counter[reason] += 1
        lesion_action_counter[f"{d['lesion_hint']}::{d['action']}"] += 1

    summary = {
        "num_prompts": len(decisions),
        "action_counts": dict(action_counter),
        "reason_counts": dict(reason_counter),
        "lesion_action_counts": dict(lesion_action_counter),
        "avg_stage1_dice": sum(stage1_dices) / len(stage1_dices) if stage1_dices else 0.0,
        "avg_stage2_baseline_dice": sum(baseline_stage2_dices) / len(baseline_stage2_dices) if baseline_stage2_dices else 0.0,
        "avg_policy_replay_dice_without_actual_rerun": sum(policy_dices) / len(policy_dices) if policy_dices else 0.0,
        "total_degradation_threshold": args.degradation_threshold,
        "total_meaningful_stage2_degradations": total_degradation,
        "flagged_meaningful_degradations": flagged_degradation,
        "missed_meaningful_degradations": missed_degradation,
        "avoided_degradations_by_fallback_stage1": avoided_degradation,
        "false_fallback_or_rerun_flags": false_fallback_or_rerun,
        "notes": [
            "needs_expand_rerun is only a flag in this replay; no new Stage 2 mask is generated here.",
            "possible_overseg_review is a risk flag by default, not an automatic fallback.",
            "policy_replay_dice uses Stage 1 only for fallback_stage1/no_stage2; expand-rerun and review cases keep current Stage 2 Dice until rerun or a safer fallback rule is implemented.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "policy_decisions.jsonl", decisions)
    write_csv(args.output_dir / "policy_decisions.csv", decisions)
    write_json(args.output_dir / "policy_summary.json", summary)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
