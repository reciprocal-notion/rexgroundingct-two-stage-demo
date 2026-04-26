import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def quantiles(values):
    if not values:
        return None
    values = sorted(values)
    return {
        "min": values[0],
        "p25": float(np_percentile(values, 25)),
        "p50": float(np_percentile(values, 50)),
        "p75": float(np_percentile(values, 75)),
        "max": values[-1],
        "mean": float(sum(values) / len(values)),
    }


def np_percentile(sorted_values, q):
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * (q / 100.0)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--stage1-summary", type=Path, required=True)
    parser.add_argument("--proposal-manifest", type=Path, required=True)
    parser.add_argument("--stage2-manifest", type=Path, required=True)
    parser.add_argument("--cluster-summary", type=Path, required=True)
    parser.add_argument("--cluster-members", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    subset_rows = load_jsonl(args.subset_manifest)
    stage1_summary = json.loads(args.stage1_summary.read_text(encoding="utf-8")) if args.stage1_summary.exists() else []
    proposal_rows = load_jsonl(args.proposal_manifest)
    stage2_rows = load_jsonl(args.stage2_manifest)
    cluster_rows = load_jsonl(args.cluster_summary)
    cluster_members = load_jsonl(args.cluster_members)

    unique_ct = sorted({row["image"] for row in subset_rows})
    prompt_count = len(subset_rows)

    prompts_per_ct = Counter(row["image"] for row in subset_rows)
    proposals_per_prompt = Counter(row["source_prediction_id"] for row in proposal_rows)
    proposals_per_ct = Counter(row["source_case_image"] for row in proposal_rows)
    reps_per_ct = Counter(row["source_case_image"] for row in cluster_rows)

    fg = [int(row["verifier"]["foreground_voxels"]) for row in stage2_rows]
    fg_ratio = [float(row["verifier"]["foreground_ratio"]) for row in stage2_rows]
    touches_border = [bool(row["verifier"]["touches_border"]) for row in stage2_rows]
    num_components = [int(row["verifier"].get("num_components", 0)) for row in stage2_rows]
    largest_component_ratio = [float(row["verifier"].get("largest_component_ratio", 0.0)) for row in stage2_rows]
    cluster_sizes = [int(row["cluster_size"]) for row in cluster_rows]

    stage1_nonempty = 0
    stage1_prompts = 0
    for case in stage1_summary:
        for pred in case.get("predictions", []):
            stage1_prompts += 1
            if int(pred.get("pred_voxel_count", 0)) > 0:
                stage1_nonempty += 1

    summary = {
        "dataset_scope": {
            "ct_count": len(unique_ct),
            "prompt_count": prompt_count,
            "avg_prompts_per_ct": round(prompt_count / max(len(unique_ct), 1), 4),
        },
        "stage1": {
            "cases_ran": len(stage1_summary),
            "prompts_ran": stage1_prompts,
            "nonempty_stage1_masks": stage1_nonempty,
            "stage1_nonempty_rate": round(stage1_nonempty / max(stage1_prompts, 1), 6),
        },
        "proposals": {
            "proposal_count_before_dedup": len(proposal_rows),
            "proposal_count_after_clustering": len(cluster_rows),
            "avg_proposals_per_prompt": round(len(proposal_rows) / max(len(proposals_per_prompt), 1), 4),
            "avg_proposals_per_ct": round(len(proposal_rows) / max(len(proposals_per_ct), 1), 4),
            "avg_clusters_per_ct": round(len(cluster_rows) / max(len(reps_per_ct), 1), 4),
            "prompts_per_ct_distribution": quantiles(list(prompts_per_ct.values())),
            "proposals_per_prompt_distribution": quantiles(list(proposals_per_prompt.values())),
            "cluster_size_distribution": quantiles(cluster_sizes),
        },
        "stage2_verifier": {
            "foreground_voxels_distribution": quantiles(fg),
            "foreground_ratio_distribution": quantiles(fg_ratio),
            "touches_border_count": int(sum(touches_border)),
            "touches_border_rate": round(sum(touches_border) / max(len(touches_border), 1), 6),
            "num_components_distribution": quantiles(num_components),
            "largest_component_ratio_distribution": quantiles(largest_component_ratio),
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_json.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
