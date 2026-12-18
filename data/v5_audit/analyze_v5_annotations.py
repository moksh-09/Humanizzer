"""Decode and summarize completed V5 blind 3-arm human editorial evaluation annotations."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze blinded V5 3-arm human annotations.")
    parser.add_argument("annotations_json", type=Path, help="Exported reviewer JSON from blind_editorial_eval_v5.html")
    parser.add_argument(
        "--key",
        type=Path,
        default=Path(__file__).resolve().parent / "blind_editorial_key_v5.json",
        help="Private blinding key JSON.",
    )
    args = parser.parse_args()

    ann_data = json.loads(args.annotations_json.read_text(encoding="utf-8"))
    key_data = json.loads(args.key.read_text(encoding="utf-8"))
    mapping = key_data.get("mapping", {})
    annotations = ann_data.get("annotations", {})

    wins: collections.Counter[str] = collections.Counter()
    dim_scores: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    factual_counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    completed = 0
    for item_id, entry in annotations.items():
        if not isinstance(entry, dict):
            continue
        item_map = mapping.get(item_id, {})
        best = entry.get("best_choice")
        if best:
            completed += 1
            resolved = item_map.get(best, best)
            wins[resolved] += 1
        for opt_label, dims in (entry.get("ratings") or {}).items():
            arm_id = item_map.get(opt_label, opt_label)
            if not isinstance(dims, dict):
                continue
            for dim_name in ("grammar", "clarity", "coherence", "technical_precision"):
                val = dims.get(dim_name)
                if val and str(val).isdigit():
                    dim_scores[arm_id][dim_name].append(int(val))
            fp = dims.get("factual_preservation")
            if fp:
                factual_counts[arm_id][fp] += 1

    print(f"Reviewer: {ann_data.get('reviewer_id', 'unknown')} | Completed: {completed}/{len(mapping)}")
    print("\nOverall Best-Choice Distribution:")
    for arm, cnt in wins.most_common():
        print(f"  {arm}: {cnt}")

    print("\nMean Dimension Ratings (1-5):")
    for arm, dmap in sorted(dim_scores.items()):
        parts = [f"{d}={sum(vs)/len(vs):.2f} (n={len(vs)})" for d, vs in sorted(dmap.items()) if vs]
        print(f"  {arm}: " + ", ".join(parts))

    print("\nFactual Preservation Judgements:")
    for arm, ctr in sorted(factual_counts.items()):
        print(f"  {arm}: {dict(ctr)}")


if __name__ == "__main__":
    main()
