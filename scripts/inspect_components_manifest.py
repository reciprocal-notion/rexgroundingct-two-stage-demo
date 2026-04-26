import argparse
import collections
import json
import math
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def percentile(sorted_values, q: float):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def bucket_counts(values, thresholds):
    counts = collections.OrderedDict()
    prev = 0
    for th in thresholds:
        counts[f"[{prev},{th})"] = sum(prev <= v < th for v in values)
        prev = th
    counts[f"[{prev},inf)"] = sum(v >= prev for v in values)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--components",
        type=Path,
        default=Path("data/rexgroundingct_2d/components_manifest.jsonl"),
    )
    parser.add_argument(
        "--parents-summary",
        type=Path,
        default=Path("data/rexgroundingct_2d/components_manifest_parents_summary.jsonl"),
    )
    args = parser.parse_args()

    component_rows = load_jsonl(args.components)
    parent_rows = load_jsonl(args.parents_summary) if args.parents_summary.exists() else []

    print(f"component_rows: {len(component_rows)}")
    print(f"parent_rows: {len(parent_rows)}")

    if not component_rows:
        return

    split_counts = collections.Counter(row["split"] for row in component_rows)
    voxel_counts = sorted(int(row["voxel_count"]) for row in component_rows)
    bbox_volumes = sorted(
        int(row["bbox_size_xyz"][0] * row["bbox_size_xyz"][1] * row["bbox_size_xyz"][2])
        for row in component_rows
    )

    print(f"splits: {dict(split_counts)}")
    print(
        "voxel_count_stats:",
        {
            "min": voxel_counts[0],
            "p25": percentile(voxel_counts, 0.25),
            "p50": percentile(voxel_counts, 0.50),
            "p75": percentile(voxel_counts, 0.75),
            "p90": percentile(voxel_counts, 0.90),
            "p95": percentile(voxel_counts, 0.95),
            "max": voxel_counts[-1],
        },
    )
    print(
        "bbox_volume_stats:",
        {
            "min": bbox_volumes[0],
            "p25": percentile(bbox_volumes, 0.25),
            "p50": percentile(bbox_volumes, 0.50),
            "p75": percentile(bbox_volumes, 0.75),
            "p90": percentile(bbox_volumes, 0.90),
            "p95": percentile(bbox_volumes, 0.95),
            "max": bbox_volumes[-1],
        },
    )
    print("voxel_count_buckets:", dict(bucket_counts(voxel_counts, [10, 50, 100, 500, 1000, 5000])))

    if parent_rows:
        kept_counts = [int(row["kept_num_components"]) for row in parent_rows]
        raw_counts = [int(row["raw_num_components"]) for row in parent_rows]
        print(
            "components_per_parent_stats:",
            {
                "raw_mean": sum(raw_counts) / len(raw_counts),
                "kept_mean": sum(kept_counts) / len(kept_counts),
                "raw_distribution": dict(collections.Counter(raw_counts)),
                "kept_distribution": dict(collections.Counter(kept_counts)),
            },
        )

    print("\nexample_rows:")
    for row in component_rows[:3]:
        print(
            json.dumps(
                {
                    "component_sample_id": row["component_sample_id"],
                    "parent_sample_id": row["parent_sample_id"],
                    "voxel_count": row["voxel_count"],
                    "bbox_xyzxyz_exclusive": row["bbox_xyzxyz_exclusive"],
                    "bbox_size_xyz": row["bbox_size_xyz"],
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
