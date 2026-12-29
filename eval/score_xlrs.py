#!/usr/bin/env python3
"""Score XLRS accuracy and the original unbiased Pass@k estimator."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def score(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for record in records:
        groups[record["id"]].append(record)
    category_values = defaultdict(list)
    for record in records:
        category_values[record["category"]].append(record["prediction"] == record["answer"])
    correct = sum(record["prediction"] == record["answer"] for record in records)
    accuracy = {
        "questions_or_runs": len(records),
        "correct": correct,
        "micro_accuracy": correct / len(records) if records else 0.0,
        "macro_accuracy": (
            sum(sum(values) / len(values) for values in category_values.values()) / len(category_values)
            if category_values else 0.0
        ),
        "groups": {
            category: {"correct": sum(values), "n": len(values), "accuracy": sum(values) / len(values)}
            for category, values in sorted(category_values.items())
        },
    }
    max_n = max((len(values) for values in groups.values()), default=0)
    k_values = [k for k in (1, 2, 4, 8, 16, 32, 64, 128, 256) if k <= max_n]
    if max_n and max_n not in k_values:
        k_values.append(max_n)
    passk = {}
    category_passk = defaultdict(dict)
    for k in k_values:
        values_by_category = defaultdict(list)
        all_values = []
        for records_for_question in groups.values():
            n = len(records_for_question)
            if n < k:
                continue
            c = sum(item["prediction"] == item["answer"] for item in records_for_question)
            failure = math.comb(n - c, k) / math.comb(n, k) if n - c >= k else 0.0
            value = 1.0 - failure
            all_values.append(value)
            values_by_category[records_for_question[0]["category"]].append(value)
        passk[f"pass@{k}"] = sum(all_values) / len(all_values) if all_values else 0.0
        for category, values in values_by_category.items():
            category_passk[category][f"pass@{k}"] = sum(values) / len(values)
    return {"accuracy": accuracy, "passk": passk, "passk_categories": dict(category_passk)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in args.inputs:
        records.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    records.sort(key=lambda item: (item["row_index"], item["run_index"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(score(records), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
