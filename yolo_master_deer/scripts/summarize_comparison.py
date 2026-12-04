"""Summarize the 45 fold/seed/model runs without mixing historical scene experiments."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from common import DATASETS, MODEL_LABELS, ROOT


def summarize(runs, output):
    tests = runs / "test_rerun/results.jsonl"
    test_results = {}
    if tests.exists():
        for line in tests.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("split") == "test" and record.get("fixed_test_sha256"):
                test_results[record["run"]] = record
    records, missing = [], []
    for fold in DATASETS:
        for seed in (42, 123, 88):
            for model in MODEL_LABELS:
                name = f"compare_{model}_{fold}_seed{seed}"
                directory = runs / name
                result = directory / "results.csv"
                if not result.is_file():
                    missing.append(name)
                    continue
                manifest_file = directory / "run_manifest.json"
                if not manifest_file.is_file():
                    raise ValueError(f"Missing provenance: {manifest_file}")
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                if (
                    manifest["model_choice"] != model
                    or manifest["fold"] != fold
                    or manifest["train_args"]["seed"] != seed
                ):
                    raise ValueError(f"Run metadata mismatch: {name}")
                with result.open(encoding="utf-8-sig", newline="") as stream:
                    curve = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(stream)]
                if not curve:
                    missing.append(name)
                    continue
                best = max(curve, key=lambda r: float(r["metrics/mAP50-95(B)"]))
                test = test_results.get(name, {})
                if test.get("fixed_test_sha256", manifest["split_hashes"]["test"]) != manifest["split_hashes"]["test"]:
                    raise ValueError(f"Test evaluation used a different fixed test: {name}")
                records.append(
                    {
                        "run": name,
                        "model": model,
                        "fold": fold,
                        "seed": seed,
                        "epochs_run": len(curve),
                        "val_map5095": float(best["metrics/mAP50-95(B)"]),
                        "val_map50": float(best["metrics/mAP50(B)"]),
                        "test_map5095": test.get("test_map5095") if test.get("ok") else None,
                        "test_map50": test.get("test_map50") if test.get("ok") else None,
                        "fixed_test_hash": manifest["split_hashes"]["test"],
                    }
                )
    hashes = {r["fixed_test_hash"] for r in records}
    if len(hashes) > 1:
        raise ValueError("Runs used different fixed tests; refusing to aggregate")
    groups = defaultdict(list)
    for record in records:
        groups[(record["model"], record["fold"])].append(record)
    aggregates = []
    for (model, fold), rows in sorted(groups.items()):
        for field in ("val_map5095", "val_map50", "test_map5095", "test_map50"):
            values = [r[field] for r in rows if r[field] is not None]
            aggregates.append(
                {
                    "model": model,
                    "fold": fold,
                    "metric": field,
                    "n": len(values),
                    "mean": statistics.mean(values) if values else None,
                    "std": statistics.stdev(values) if len(values) > 1 else None,
                }
            )
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "expected_runs": 45,
        "completed_runs": len(records),
        "missing_runs": missing,
        "note": "Three seeds summarized within each fold. Shared test and overlapping training sets: nine scores are not independent test replications.",
        "records": records,
        "per_fold_seed_aggregates": aggregates,
    }
    (output / "comparison_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, rows in (("comparison_runs.csv", records), ("comparison_aggregates.csv", aggregates)):
        with (output / name).open("w", encoding="utf-8", newline="") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps({"completed": len(records), "missing": len(missing), "output": str(output)}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/comparison_summary")
    args = parser.parse_args()
    summarize(args.runs_dir, args.output_dir)


if __name__ == "__main__":
    main()
