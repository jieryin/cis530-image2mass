"""Analyze saved CIS530 test predictions and prepare a visual review packet."""

import argparse
import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path


def read_index(text, key):
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    index = {row[key]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate {key} in input")
    return index


def git_pairs(repo, filename):
    text = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"HEAD:pairs/{filename}"], text=True
    )
    return read_index(text, "pair_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Export product photos for visual review")
    parser.add_argument("--sample", type=int, default=30)
    args = parser.parse_args()
    if args.sample < 1:
        parser.error("--sample must be positive")
    repo = args.repo.resolve()
    pairs = git_pairs(repo, "test_pairs.jsonl")
    hard = git_pairs(repo, "test_volume_wrong_pairs.jsonl")
    if any(pairs.get(key) != row for key, row in hard.items()):
        raise ValueError("Hard pairs must match the full test set")

    paths = {
        "GPT Pointwise": repo / "openai_strong_baseline/pointwise/output/test",
        "Qwen Pointwise ZS": repo / "qwen_strong_baseline/pointwise/output/test",
        "Pointwise LoRA": repo / "finetune/pointwise_finetune/pointwise-qwen3-vl-2b/test",
    }
    predictions, weights = {}, {}
    for name, path in paths.items():
        pred = read_index((path / "preds.jsonl").read_text(), "pair_id")
        if pred.keys() != pairs.keys() or any(r["pred"] not in {"A", "B"} for r in pred.values()):
            raise ValueError(f"Invalid prediction coverage or labels: {name}")
        predictions[name] = {key: row["pred"] for key, row in pred.items()}
        filename = "weights.jsonl" if name == "Pointwise LoRA" else "weight_preds.jsonl"
        rows = read_index((path / filename).read_text(), "id")
        weights[name] = {key: float(row["weight_lb"]) for key, row in rows.items()}
        object_ids = {row[f"id_{side}"] for row in pairs.values() for side in ("a", "b")}
        if not object_ids <= weights[name].keys() or any(
            not math.isfinite(weights[name][key]) for key in object_ids
        ):
            raise ValueError(f"Invalid object weight coverage or values: {name}")

    buckets = {}
    for key, row in pairs.items():
        ratio = max(row["weight_a"], row["weight_b"]) / min(row["weight_a"], row["weight_b"])
        buckets[key] = (
            "Volume-rule error" if key in hard else "Volume-rule correct",
            "ratio < 1.5" if ratio < 1.5 else "ratio >= 1.5",
        )

    summary = [
        "# CIS530 test error analysis",
        "",
        f"Source commit: `{subprocess.check_output(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'], text=True).strip()}`.",
        "",
        "| System | Full correct | Hard correct |",
        "|---|---:|---:|",
    ]
    errors = {}
    for name, pred in predictions.items():
        errors[name] = {key for key, row in pairs.items() if pred[key] != row["label"]}
        summary.append(f"| {name} | {len(pairs) - len(errors[name])}/{len(pairs)} | "
                       f"{len(hard) - len(errors[name] & hard.keys())}/{len(hard)} |")

    for name in ("GPT Pointwise", "Pointwise LoRA"):
        summary.extend(["", f"## {name} error distribution", "",
                        "| Slice | Errors / slice | Slice error rate | Share of all errors |",
                        "|---|---:|---:|---:|"])
        totals = Counter(buckets.values())
        wrong = Counter(buckets[key] for key in errors[name])
        for bucket, n in sorted(totals.items()):
            count = wrong[bucket]
            summary.append(f"| {', '.join(bucket)} | {count}/{n} | {count / n:.1%} | "
                           f"{count / max(1, len(errors[name])):.1%} |")

    examples = {}
    summary.extend(["", "## Matched outcomes and examples", ""])
    for base in ("Qwen Pointwise ZS", "GPT Pointwise"):
        extension_errors = errors["Pointwise LoRA"]
        fixed = sorted(errors[base] - extension_errors)
        regressed = sorted(extension_errors - errors[base])
        shared = sorted(extension_errors & errors[base])
        summary.extend([
            f"Compared with {base}: {len(fixed)} corrected, {len(regressed)} newly incorrect, "
            f"{len(shared)} wrong in both, {len(pairs) - len(errors[base] | extension_errors)} correct in both.",
            "",
        ])
        for description, keys, preferred in (
            ("Corrected", fixed, "test-00035"),
            ("Newly incorrect", regressed, "test-00108"),
            ("Both wrong", shared, "test-00011"),
        ):
            if not keys:
                continue
            key = preferred if preferred in keys else keys[0]
            examples[key] = pairs[key]
            row = pairs[key]
            summary.append(
                f"- {description} vs. {base}, `{key}`: gold {row['label']}, "
                f"{predictions[base][key]} → {predictions['Pointwise LoRA'][key]}. "
                f"Gold A/B {row['weight_a']:g}/{row['weight_b']:g} lb. "
                f"LoRA A/B {weights['Pointwise LoRA'][row['id_a']]:.3f}/"
                f"{weights['Pointwise LoRA'][row['id_b']]:.3f} lb."
            )
        summary.append("")

    reviews = ["# Manual visual review", "",
               "Assign one dominant category per case, or use unclear. "
               "Record what you can see and what the weight predictions show.", ""]
    for name in ("GPT Pointwise", "Pointwise LoRA"):
        selected = random.Random(42).sample(sorted(errors[name]), min(args.sample, len(errors[name])))
        reviews.extend([f"## {name} — {len(selected)} sampled errors (seed 42)", ""])
        for key in selected:
            examples[key] = pairs[key]
            row = pairs[key]
            guess = weights[name]
            photos = f" [A](images/{key}-A.png) · [B](images/{key}-B.png)" if args.data_root else ""
            reviews.extend([
                f"- `{key}`{photos} — gold {row['label']} "
                f"({row['weight_a']:g}/{row['weight_b']:g} lb), "
                f"predicted {predictions[name][key]} "
                f"({guess[row['id_a']]:.3f}/{guess[row['id_b']]:.3f} lb).",
                "  - Category: [ ]",
                "  - Evidence: [ ]",
            ])
        reviews.append("")

    args.output.mkdir(parents=True, exist_ok=False)
    if args.data_root:
        sys.path.insert(0, str(repo))
        from load_record import load_record

        data_root = args.data_root.resolve()
        images = args.output / "images"
        images.mkdir()
        for key, row in examples.items():
            for side in ("a", "b"):
                path = (data_root / row[f"path_{side}"]).resolve()
                if not path.is_relative_to(data_root):
                    raise ValueError(f"Record outside data root: {path}")
                record = load_record(path)
                with record["image"] as image:
                    if record["id"] != row[f"id_{side}"]:
                        raise ValueError(f"Record ID mismatch: {key} {side}")
                    image.thumbnail((512, 512))
                    image.save(images / f"{key}-{side.upper()}.png")
        summary.extend(["## Example images", ""])
        for key in list(examples)[:]:
            # The examples were added before the sampled review cases.
            if any(f"`{key}`" in line for line in summary):
                summary.append(f"- {key}: [A](images/{key}-A.png) · [B](images/{key}-B.png)")

    (args.output / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (args.output / "review.md").write_text("\n".join(reviews) + "\n", encoding="utf-8")
    print(f"Wrote {args.output / 'summary.md'} and {args.output / 'review.md'}")


if __name__ == "__main__":
    main()
