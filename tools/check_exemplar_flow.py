#!/usr/bin/env python3
import argparse
import json
from collections import Counter


def load_exemplar_lengths(jsonl_path):
    counts = Counter()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            exemplars = data.get("exemplars", [])
            counts[len(exemplars)] += 1
    return counts


def check_batch_variability(length_counts, batch_size):
    expanded = []
    for length, cnt in sorted(length_counts.items()):
        expanded.extend([length] * cnt)
    if not expanded:
        return 0, 0, 0

    variable_batches = 0
    total_batches = 0
    for i in range(0, len(expanded), batch_size):
        batch = expanded[i : i + batch_size]
        if not batch:
            continue
        total_batches += 1
        if min(batch) != max(batch):
            variable_batches += 1
    return variable_batches, total_batches, len(expanded)


def main():
    parser = argparse.ArgumentParser(description="Check exemplar length flow in ODVG jsonl.")
    parser.add_argument("--jsonl", required=True, help="Path to ODVG jsonl file.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for variability check.")
    args = parser.parse_args()

    counts = load_exemplar_lengths(args.jsonl)
    if not counts:
        print("No valid records found.")
        return

    print("Exemplar length distribution:")
    for k, v in sorted(counts.items()):
        print(f"  len={k}: {v}")

    v_batches, t_batches, total_samples = check_batch_variability(counts, args.batch_size)
    print(f"\nTotal samples: {total_samples}")
    print(f"Batch size: {args.batch_size}")
    print(f"Variable-length batches (min!=max): {v_batches}/{t_batches}")

    if len(counts) == 1:
        only_len = next(iter(counts.keys()))
        print(f"\n[WARN] Dataset is single-length only (all exemplar len={only_len}).")
        print("       This cannot validate variable-length exemplar training behavior.")
    else:
        print("\n[OK] Dataset contains multiple exemplar lengths.")


if __name__ == "__main__":
    main()
