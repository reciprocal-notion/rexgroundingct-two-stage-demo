import argparse
import collections
import json
import random
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def entity_bin(entity_count: int) -> str:
    if entity_count <= 1:
        return "1"
    if entity_count == 2:
        return "2"
    if entity_count == 3:
        return "3"
    return "4+"


def build_image_groups(rows):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["image"]].append(row)

    image_groups = []
    for image_path, image_rows in grouped.items():
        split = image_rows[0]["split"]
        max_entity = max(int(r["entity_count"]) for r in image_rows)
        prompt_count = len(image_rows)
        image_groups.append(
            {
                "image": image_path,
                "split": split,
                "prompt_count": prompt_count,
                "max_entity_count": max_entity,
                "entity_bin": entity_bin(max_entity),
                "rows": image_rows,
            }
        )
    return image_groups


def proportional_allocation(strata_sizes: dict[str, int], target_total: int):
    total_available = sum(strata_sizes.values())
    if total_available == 0:
        return {k: 0 for k in strata_sizes}

    target_total = min(target_total, total_available)
    quotas = {k: 0 for k in strata_sizes}

    non_empty = [k for k, v in strata_sizes.items() if v > 0]
    if target_total >= len(non_empty):
        for key in non_empty:
            quotas[key] = 1
        remaining = target_total - len(non_empty)
    else:
        ordered = sorted(non_empty, key=lambda k: strata_sizes[k], reverse=True)
        for key in ordered[:target_total]:
            quotas[key] = 1
        return quotas

    if remaining <= 0:
        return quotas

    fractional = []
    for key, size in strata_sizes.items():
        if size <= 0:
            continue
        raw = remaining * (size / total_available)
        base = int(raw)
        quotas[key] += min(base, max(0, size - quotas[key]))
        fractional.append((raw - base, key))

    assigned = sum(quotas.values())
    still_needed = target_total - assigned

    if still_needed > 0:
        for _frac, key in sorted(fractional, reverse=True):
            if still_needed <= 0:
                break
            if quotas[key] < strata_sizes[key]:
                quotas[key] += 1
                still_needed -= 1

    return quotas


def sample_image_groups(image_groups, num_images: int, seed: int):
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for group in image_groups:
        key = f"{group['split']}|entity_bin={group['entity_bin']}"
        strata[key].append(group)

    for key in strata:
        rng.shuffle(strata[key])
        strata[key].sort(key=lambda g: (-g["prompt_count"], g["image"]))

    strata_sizes = {k: len(v) for k, v in strata.items()}
    quotas = proportional_allocation(strata_sizes, num_images)

    selected = []
    for key, quota in sorted(quotas.items()):
        selected.extend(strata[key][:quota])

    if len(selected) < min(num_images, len(image_groups)):
        selected_images = {g["image"] for g in selected}
        remaining_groups = [g for g in image_groups if g["image"] not in selected_images]
        rng.shuffle(remaining_groups)
        remaining_groups.sort(key=lambda g: (-g["prompt_count"], g["image"]))
        need = min(num_images, len(image_groups)) - len(selected)
        selected.extend(remaining_groups[:need])

    selected.sort(key=lambda g: (g["split"], g["image"]))
    return selected, quotas, strata_sizes


def summarize_rows(rows):
    split_counts = collections.Counter(r["split"] for r in rows)
    entity_bins = collections.Counter(entity_bin(int(r["entity_count"])) for r in rows)
    images = {r["image"] for r in rows}
    return {
        "rows": len(rows),
        "unique_images": len(images),
        "split_counts": dict(split_counts),
        "entity_bin_counts": dict(entity_bins),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_2d/manifest_2d.jsonl"),
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=50,
        help="Number of unique CT volumes to include in the subset.",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=None,
    )
    parser.add_argument("--seed", type=int, default=20260423)
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    image_groups = build_image_groups(rows)
    selected_groups, quotas, strata_sizes = sample_image_groups(
        image_groups=image_groups,
        num_images=args.num_images,
        seed=args.seed,
    )

    subset_rows = []
    for group in selected_groups:
        subset_rows.extend(group["rows"])

    subset_rows.sort(key=lambda r: (r["split"], r["image"], r["id"]))

    if args.out_manifest is None:
        args.out_manifest = Path(
            f"data/rexgroundingct_stage1_subset/manifest_stage1_subset_{args.num_images}images.jsonl"
        )
    if args.out_summary is None:
        args.out_summary = Path(
            f"data/rexgroundingct_stage1_subset/manifest_stage1_subset_{args.num_images}images_summary.json"
        )

    write_jsonl(args.out_manifest, subset_rows)

    summary = {
        "source_manifest": str(args.manifest).replace("\\", "/"),
        "num_requested_images": args.num_images,
        "seed": args.seed,
        "selected_image_count": len({r["image"] for r in subset_rows}),
        "selected_row_count": len(subset_rows),
        "subset_summary": summarize_rows(subset_rows),
        "strata_sizes": strata_sizes,
        "strata_quotas": quotas,
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote manifest: {args.out_manifest}")
    print(f"wrote summary:  {args.out_summary}")
    print(json.dumps(summary["subset_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
