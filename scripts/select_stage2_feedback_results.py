from __future__ import annotations

import argparse
import csv
import json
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


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def should_select_rerun(policy_row: dict, original_verifier: dict) -> tuple[bool, str]:
    """Heuristic selector that does not use GT metrics.

    This is intentionally conservative: rerun is selected only for border-touching
    large-lesion patterns where the first 50-CT replay suggests expansion helps.
    """
    if policy_row["action"] != "needs_expand_rerun":
        return False, "not_expand_rerun_candidate"

    lesion = policy_row["lesion_hint"]
    fg = float(original_verifier.get("foreground_ratio", 0.0))

    if lesion == "patchy_consolidation":
        return False, "patchy_keep_original_until_better_selector"
    if lesion == "cavitary_cyst":
        return True, "cavitary_border_touch_select_rerun"
    if lesion == "mass":
        if fg <= 0.10:
            return True, "mass_original_fg_too_small"
        if 0.18 <= fg <= 0.25:
            return True, "mass_mid_fg_border_touch"
        if fg >= 0.41:
            return True, "mass_high_fg_border_touch"
        return False, "mass_fg_band_keep_original"

    return False, "unhandled_lesion_keep_original"


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def summarize(rows: list[dict], include_no_stage2_as_zero: bool) -> dict:
    dices = []
    recalls = []
    for row in rows:
        selected = row.get("selected_stage2")
        if selected:
            dices.append(float(selected["dice"]))
            recalls.append(float(selected["recall"]))
        elif include_no_stage2_as_zero:
            dices.append(0.0)
            recalls.append(0.0)
    return {
        "count": len(dices),
        "avg_dice": mean(dices),
        "avg_recall": mean(recalls),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=Path, default=Path("outputs/eval_two_stage_pipeline_subset50_fixed_full.json"))
    parser.add_argument(
        "--policy-decisions",
        type=Path,
        default=Path("outputs/stage2_feedback_policy_subset50/policy_decisions.jsonl"),
    )
    parser.add_argument(
        "--original-stage2-manifest",
        type=Path,
        default=Path("outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl"),
    )
    parser.add_argument(
        "--rerun-eval-csv",
        type=Path,
        default=Path("outputs/eval_stage2_feedback_expand_rerun_subset50.csv"),
    )
    parser.add_argument("--output-json", type=Path, default=Path("outputs/stage2_feedback_selected_subset50_eval.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/stage2_feedback_selected_subset50_decisions.csv"))
    args = parser.parse_args()

    payload = load_json(args.eval_json)
    policy_by_id = {row["id"]: row for row in load_jsonl(args.policy_decisions)}
    original_stage2_by_proposal = {row["proposal_id"]: row for row in load_jsonl(args.original_stage2_manifest)}
    rerun_by_id = {row["id"]: row for row in load_csv(args.rerun_eval_csv)}

    selected_rows = []
    decision_rows = []
    oracle_rows = []

    for row in payload["per_prompt"]:
        pred_id = row["id"]
        best_stage2 = row.get("best_stage2")
        selected_stage2 = dict(best_stage2) if best_stage2 else None
        oracle_stage2 = dict(best_stage2) if best_stage2 else None
        decision = "original_stage2" if best_stage2 else "no_stage2"
        reason = "not_feedback_candidate"

        policy = policy_by_id.get(pred_id)
        if policy and best_stage2:
            original_verifier = original_stage2_by_proposal.get(best_stage2["proposal_id"], {}).get("verifier", {})
            use_rerun, reason = should_select_rerun(policy, original_verifier)
            rerun = rerun_by_id.get(pred_id)
            if use_rerun and rerun:
                selected_stage2 = {
                    "proposal_id": rerun["rerun_proposal_id"],
                    "dice": float(rerun["rerun_stage2_dice"]),
                    "recall": float(rerun["rerun_stage2_recall"]),
                    "precision": float(rerun["rerun_stage2_precision"]),
                    "pred_voxels": int(float(rerun["rerun_pred_voxels"])),
                    "source": "feedback_expand_rerun",
                }
                decision = "feedback_rerun"
            elif policy["action"] == "needs_expand_rerun":
                decision = "keep_original_after_feedback_review"

            if rerun and oracle_stage2 and float(rerun["rerun_stage2_dice"]) > float(oracle_stage2["dice"]):
                oracle_stage2 = {
                    "proposal_id": rerun["rerun_proposal_id"],
                    "dice": float(rerun["rerun_stage2_dice"]),
                    "recall": float(rerun["rerun_stage2_recall"]),
                    "precision": float(rerun["rerun_stage2_precision"]),
                    "pred_voxels": int(float(rerun["rerun_pred_voxels"])),
                    "source": "oracle_feedback_expand_rerun",
                }

        selected_row = dict(row)
        selected_row["selected_stage2"] = selected_stage2
        selected_rows.append(selected_row)

        oracle_row = dict(row)
        oracle_row["selected_stage2"] = oracle_stage2
        oracle_rows.append(oracle_row)

        decision_rows.append(
            {
                "id": pred_id,
                "decision": decision,
                "reason": reason,
                "stage1_dice": row["stage1"]["dice"],
                "original_stage2_dice": best_stage2["dice"] if best_stage2 else 0.0,
                "selected_stage2_dice": selected_stage2["dice"] if selected_stage2 else 0.0,
                "selected_stage2_recall": selected_stage2["recall"] if selected_stage2 else 0.0,
                "original_stage2_proposal_id": best_stage2["proposal_id"] if best_stage2 else None,
                "selected_stage2_proposal_id": selected_stage2["proposal_id"] if selected_stage2 else None,
                "policy_action": policy["action"] if policy else None,
                "lesion_hint": policy["lesion_hint"] if policy else None,
                "prompt": row["prompt"],
            }
        )

    baseline_stage2_rows = []
    for row in payload["per_prompt"]:
        baseline_stage2_rows.append({"selected_stage2": row.get("best_stage2")})

    summary = {
        "baseline_original_stage2_stage2_only": summarize(baseline_stage2_rows, include_no_stage2_as_zero=False),
        "baseline_original_stage2_all_prompts": summarize(baseline_stage2_rows, include_no_stage2_as_zero=True),
        "feedback_selected_stage2_only": summarize(selected_rows, include_no_stage2_as_zero=False),
        "feedback_selected_all_prompts": summarize(selected_rows, include_no_stage2_as_zero=True),
        "oracle_best_of_original_or_rerun_stage2_only": summarize(oracle_rows, include_no_stage2_as_zero=False),
        "oracle_best_of_original_or_rerun_all_prompts": summarize(oracle_rows, include_no_stage2_as_zero=True),
        "num_feedback_rerun_selected": sum(1 for row in decision_rows if row["decision"] == "feedback_rerun"),
        "num_feedback_review_kept_original": sum(
            1 for row in decision_rows if row["decision"] == "keep_original_after_feedback_review"
        ),
        "note": "Oracle uses GT Dice to choose original vs rerun and is only an upper bound, not a deployable policy.",
    }

    out_payload = {
        "summary": summary,
        "per_prompt": selected_rows,
    }
    write_json(args.output_json, out_payload)
    write_csv(args.output_csv, decision_rows)
    print(args.output_json.resolve())
    print(args.output_csv.resolve())


if __name__ == "__main__":
    main()
