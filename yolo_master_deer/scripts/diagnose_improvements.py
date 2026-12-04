"""Report approved deer baseline metrics and select containment thresholds using validation only."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys

from common import load_local_ultralytics, sha256
from improvement_data import OUTPUT, write_json


def compact(result):
    """Keep per-image records in a separate artifact."""
    return {key: value for key, value in result.items() if key != "per_image"}


def save_score(folder, result):
    """Write aggregate and image-level metrics separately."""
    write_json(folder / "summary.json", compact(result))
    write_json(folder / "per_image.json", result["per_image"])


def run_baseline():
    """Establish the complete 18-run DUP table and matched-validation AP."""
    from improvement_evaluation import load_predictions, score

    source = OUTPUT / "diagnostics/baseline_test"
    native = {row["run"]: row for row in load_predictions(source / "results.jsonl") if row.get("ok")}
    if len(native) != 18:
        raise RuntimeError(f"Expected 18 completed native test runs, found {len(native)}")
    table = []
    official = {
        row["run"]: row for row in load_predictions(OUTPUT.parent / "runs/test_rerun/results.jsonl") if row.get("ok")
    }
    for run, reference in sorted(native.items()):
        path = source / run / "predictions.jsonl"
        result = score(load_predictions(path))
        if abs(result["map5095"] - reference["test_map5095"]) > 1e-8:
            raise RuntimeError(f"Cached AP differs from native validator: {run}")
        if abs(reference["test_map5095"] - official[run]["test_map5095"]) > 1e-8:
            raise RuntimeError(f"Isolated native AP differs from official baseline: {run}")
        save_score(OUTPUT / "diagnostics/baseline_metrics" / run, result)
        table.append({"run": run, **compact(result), "prediction_sha256": sha256(path)})
    write_json(OUTPUT / "diagnostics/baseline_dup.json", table)
    with (OUTPUT / "diagnostics/baseline_dup.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    selected = set((OUTPUT / "manifests/val_test_like.txt").read_text(encoding="utf-8").splitlines())
    gap = []
    for path in sorted((OUTPUT / "diagnostics/baseline_val").glob("compare_*_day_seed*/predictions.jsonl")):
        rows = load_predictions(path)
        result = score(rows, selected_images=selected)
        save_score(OUTPUT / "diagnostics/baseline_gap" / path.parent.name, result)
        gap.append(
            {
                "run": path.parent.name,
                **compact(result),
                "full_val_map5095": score(rows)["map5095"],
                "original_test_map5095": native[path.parent.name]["test_map5095"],
            }
        )
    if len(gap) != 6:
        raise RuntimeError(f"Expected six day validation streams, found {len(gap)}")
    write_json(OUTPUT / "diagnostics/baseline_gap.json", gap)
    print("Complete: 18 DUP baselines, six matched-validation AP values; cached AP agrees with native AP", flush=True)


def select_a1():
    """Freeze a single threshold pair before evaluating its test behavior."""
    from improvement_evaluation import load_predictions, score

    selected_path = OUTPUT / "diagnostics/a1_selection.json"
    if selected_path.exists():
        raise FileExistsError("A1 thresholds already frozen; do not reselect after viewing test")
    streams = sorted((OUTPUT / "diagnostics/baseline_val").glob("compare_*_day_seed*/predictions.jsonl"))
    if len(streams) != 6:
        raise RuntimeError("All six day validation streams are required before threshold selection")
    rows = {path.parent.name: load_predictions(path) for path in streams}
    baseline = {run: score(values) for run, values in rows.items()}
    grid = []
    for threshold in (0.7, 0.8, 0.9):
        for ratio in (0.3, 0.4, 0.5):
            results = {run: score(values, threshold, ratio) for run, values in rows.items()}
            safe = all(
                result["kill_rate_eligible"] is not None
                and result["kill_rate_all"] < 0.02
                and result["kill_rate_eligible"] < 0.02
                for result in results.values()
            )
            before = sum(result["duplicate_images"] for result in baseline.values())
            after = sum(result["duplicate_images"] for result in results.values())
            reduction = 1 - after / before if before else None
            entry = {
                "threshold": threshold,
                "area_ratio": ratio,
                "safe": safe,
                "dup_reduction": reduction,
                "mean_map5095": statistics.mean(result["map5095"] for result in results.values()),
                "runs": {run: compact(result) for run, result in results.items()},
            }
            grid.append(entry)
            print(f"val tau={threshold}, r={ratio}: safe={safe}, DUP reduction={reduction}", flush=True)
    write_json(OUTPUT / "diagnostics/a1_val_grid.json", grid)
    candidates = [
        entry
        for entry in grid
        if entry["safe"] and entry["dup_reduction"] is not None and entry["dup_reduction"] >= 0.5
    ]
    if candidates:
        best = max(
            candidates,
            key=lambda entry: (
                entry["dup_reduction"],
                entry["mean_map5095"],
                -abs(entry["threshold"] - 0.8) - abs(entry["area_ratio"] - 0.4),
            ),
        )
        decision = {
            "status": "frozen_for_single_test",
            "threshold": best["threshold"],
            "area_ratio": best["area_ratio"],
            "val_dup_reduction": best["dup_reduction"],
        }
    else:
        decision = {"status": "rejected_on_validation", "reason": "No grid point meets DUP>=50% and both kill rates<2%"}
    decision["validation_prediction_hashes"] = {path.parent.name: sha256(path) for path in streams}
    write_json(selected_path, decision)
    print(json.dumps(decision, ensure_ascii=False), flush=True)


def test_a1():
    """Evaluate the validation-frozen setting once through the official test entry point."""
    decision = json.loads((OUTPUT / "diagnostics/a1_selection.json").read_text(encoding="utf-8"))
    if decision["status"] != "frozen_for_single_test":
        print("A1 rejected on validation; no test threshold search or evaluation", flush=True)
        return
    out_dir = OUTPUT / "diagnostics/a1_test"
    if out_dir.exists():
        raise FileExistsError("A1 test already started; refusing repeated test evaluation")
    for run, expected_hash in decision["validation_prediction_hashes"].items():
        if sha256(OUTPUT / "diagnostics/baseline_val" / run / "predictions.jsonl") != expected_hash:
            raise RuntimeError("Frozen validation predictions changed")
    subprocess.run(
        [
            sys.executable,
            str(OUTPUT.parent / "scripts/evaluate_test_all.py"),
            "--scene",
            "day",
            "--split",
            "test",
            "--output-dir",
            str(out_dir),
            "--data-dir",
            str(OUTPUT / "configs"),
            "--export-predictions",
            "--use-iomin-suppress",
            "--iomin-threshold",
            str(decision["threshold"]),
            "--iomin-area-ratio",
            str(decision["area_ratio"]),
        ],
        check=True,
    )
    records = [json.loads(line) for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(records) != 6 or any(not row.get("ok") for row in records):
        raise RuntimeError("Final A1 evaluation incomplete; inspect error records, do not change thresholds")


def report():
    """Write an auditable stage report, retaining unmeasurable metrics as unavailable."""
    dup = json.loads((OUTPUT / "diagnostics/baseline_dup.json").read_text(encoding="utf-8"))
    gap = json.loads((OUTPUT / "diagnostics/baseline_gap.json").read_text(encoding="utf-8"))
    selection = json.loads((OUTPUT / "diagnostics/a1_selection.json").read_text(encoding="utf-8"))
    lines = [
        "# 第0步与A1阶段报告",
        "",
        "全部新数据、预测和报告位于runs2；原始数据和runs未写入。",
        "",
        "## 完整18组DUP基线",
        "",
        "| run | mAP50-95 | 重复图/总图 | DUP | 重复框对 | 多余框数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in dup:
        lines.append(
            f"| {row['run']} | {row['map5095']:.6f} | {row['duplicate_images']}/{row['images']} | "
            f"{row['dup_rate']:.4%} | {row['pairs']} | {row['extra_boxes']} |"
        )
    lines += [
        "",
        "## 同构成验证",
        "",
        "联合分层匹配子集仅57图，固定seed=20261107；",
        "test存在而val缺失的multiple_w0层在子集中为0，仍有残余分布差异，不能宣称完全同构成。",
        "AP从完整val的原生预测缓存重算，保留完整val的推理批形状，未将test AP用于选参。",
        "",
        "| run | 原val AP | 子集AP | 原test AP |",
        "|---|---:|---:|---:|",
    ]
    for row in gap:
        lines.append(
            f"| {row['run']} | {row['full_val_map5095']:.6f} | {row['map5095']:.6f} | "
            f"{row['original_test_map5095']:.6f} |"
        )
    lines += ["", "| 模型 | 同构成val AP均值±std | 中位数 | 原test AP均值±std | 中位数 |", "|---|---:|---:|---:|---:|"]
    for model in ("master", "yolov8n"):
        values = [row for row in gap if f"compare_{model}_" in row["run"]]
        matched = [row["map5095"] for row in values]
        test = [row["original_test_map5095"] for row in values]
        lines.append(
            f"| {model} | {statistics.mean(matched):.6f} ± {statistics.stdev(matched):.6f} | "
            f"{statistics.median(matched):.6f} | {statistics.mean(test):.6f} ± "
            f"{statistics.stdev(test):.6f} | {statistics.median(test):.6f} |"
        )
    lines += [
        "",
        "原val列为本轮960/8原生入口重新计算的值，未混用训练回调日志中的val指标。",
        "Master原生加载记录的四层use_sparse_inference均为False；保持检查点状态，未强切稀疏。",
        "因此不能将本轮口径称为已验证的稀疏推理，也不能直接用历史训练val作因果比较。",
    ]
    lines += [
        "",
        "## FP-bg与训练停止条件",
        "",
        "视觉复核day/val的2张和day/test的8张空标签图：均未见盆。",
        "训练集58张空标签中3张可见盆，其中候选#2右侧仍可见鹿的局部，排除；#3/#4未见鹿。",
        "两张现有含盆无鹿图已属于原训练集，不能复制充作新增独立负样本；原标签未修改。",
        "因此含盆无鹿独立评估清单为空，FP-bg为不可测（N/A），不能以0误报代替。",
        "新增训练来源至少需70张，同时满足最终总空标签≤12%（当前上限113张）。",
        "按已批准计划第6节第1条，缺少FP-bg基线时停止C/B改进训练；不消耗其余训练预算。",
        "A1作为独立后处理诊断继续，不声称三问题已全部解决。",
        "",
        "## A1阈值决策",
        "",
        "```json",
        json.dumps(selection, ensure_ascii=False, indent=2),
        "```",
        "",
        "仅在val筛选统一阈值，冻结后test只验收一次；开关默认关闭。",
    ]
    if selection["status"] == "frozen_for_single_test":
        grid = json.loads((OUTPUT / "diagnostics/a1_val_grid.json").read_text(encoding="utf-8"))
        chosen = next(
            row
            for row in grid
            if row["threshold"] == selection["threshold"] and row["area_ratio"] == selection["area_ratio"]
        )
        lines += [
            "",
            "| val run | 全部双目标图 | 原本两只均检出图 | 新增误杀图 | 误杀率/全部 | 误杀率/原检出 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for run, row in chosen["runs"].items():
            lines.append(
                f"| {run} | {row['double_images']} | {row['eligible_double_images']} | "
                f"{row['killed_double_images']} | {row['kill_rate_all']:.4%} | "
                f"{row['kill_rate_eligible']:.4%} |"
            )
    result_path = OUTPUT / "diagnostics/a1_test/results.jsonl"
    if result_path.exists():
        from improvement_evaluation import load_predictions, score

        native = {row["run"]: row for row in load_predictions(result_path) if row.get("ok")}
        results = []
        before_by_run = {row["run"]: row for row in dup}
        for run, reference in sorted(native.items()):
            result = score(load_predictions(result_path.parent / run / "predictions.jsonl"))
            if abs(result["map5095"] - reference["test_map5095"]) > 1e-8:
                raise RuntimeError("Final A1 cached/native AP mismatch")
            before = before_by_run[run]
            reduction = 1 - result["dup_rate"] / before["dup_rate"] if before["dup_rate"] else None
            delta = result["map5095"] - before["map5095"]
            passed = reduction is not None and reduction >= 0.5 and delta >= -0.005
            results.append(
                {"run": run, **compact(result), "delta_map5095": delta, "dup_reduction": reduction, "passed": passed}
            )
            save_score(OUTPUT / "diagnostics/a1_metrics" / run, result)
        write_json(OUTPUT / "diagnostics/a1_test_summary.json", results)
        lines += [
            "",
            "## 基线与A1对照（day，3 seeds）",
            "",
            "| 模型 | AP前均值±std | AP后均值±std | AP中位数前→后 | DUP前→后 | FP-bg | 超过噪声 |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        seed_notes = []
        decisions = []
        for model in ("master", "yolov8n"):
            after = [row for row in results if f"compare_{model}_" in row["run"]]
            if len(after) != 3:
                raise RuntimeError("Three seeds per model required for final report")
            before = [before_by_run[row["run"]] for row in after]
            b, a = [row["map5095"] for row in before], [row["map5095"] for row in after]
            all_baseline = [
                [row["map5095"] for row in dup if f"compare_{m}_day_" in row["run"]] for m in ("master", "yolov8n")
            ]
            noise = max(*(statistics.stdev(values) for values in all_baseline), statistics.stdev(a))
            exceeds = abs(statistics.mean(a) - statistics.mean(b)) > noise
            mean_delta = statistics.mean(a) - statistics.mean(b)
            decisions.append(
                {
                    "model": model,
                    "mean_delta_ap": mean_delta,
                    "mean_ap_gate_passed": mean_delta >= -0.005,
                    "all_seed_gates_passed": all(row["passed"] for row in after),
                    "adopt_for_day": mean_delta >= -0.005 and all(row["passed"] for row in after),
                }
            )
            lines.append(
                f"| {model} | {statistics.mean(b):.6f} ± {statistics.stdev(b):.6f} | "
                f"{statistics.mean(a):.6f} ± {statistics.stdev(a):.6f} | "
                f"{statistics.median(b):.6f} → {statistics.median(a):.6f} | "
                f"{statistics.mean(row['dup_rate'] for row in before):.4%} → "
                f"{statistics.mean(row['dup_rate'] for row in after):.4%} | N/A | {'是' if exceeds else '否'} |"
            )
            for row in after:
                if row["run"].endswith("seed0"):
                    seed_notes.append(
                        f"\n{model} seed0：AP {before_by_run[row['run']]['map5095']:.6f} → "
                        f"{row['map5095']:.6f}；保留离群值，不剔除。\n"
                    )
        lines += seed_notes
        write_json(OUTPUT / "diagnostics/a1_adoption.json", decisions)
        lines += ["", "## 采纳结论", ""]
        for decision in decisions:
            decision_text = "满足A1门槛，可在day显式启用" if decision["adopt_for_day"] else "未通过A1门槛，不采纳"
            lines.append(f"{decision['model']}/day：AP均值变化{decision['mean_delta_ap']:+.6f}；{decision_text}。")
            failed = [row for row in results if f"compare_{decision['model']}_" in row["run"] and not row["passed"]]
            for row in failed:
                lines.append(f"{row['run']}：AP变化{row['delta_map5095']:+.6f}，逐seed验收未通过。")
        lines += [
            "",
            "不在test上调阈值补救。默认开关继续关闭；有效性只限本轮day，night/mixed未开启A1验收，不自动扩展。",
            "AP变化未超过种子噪声时不能称为AP提升。去重结论与AP提升分开报告。",
        ]
        lines += [
            "",
            "逐seed验收及DUP降幅见a1_test_summary.json；",
            "AP差异未超过噪声时不称AP提升。默认关闭，是否采纳按所有验收门槛判断。",
        ]
    (OUTPUT / "stage0_a1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report: {OUTPUT / 'stage0_a1_report.md'}", flush=True)


def main():
    """Dispatch explicit phases; dry-run is the default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("baseline", "a1", "a1-test", "report"), required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        print(f"Dry-run: phase={args.phase}; all writes under {OUTPUT}")
        return
    os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "runtime_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    load_local_ultralytics()
    import torch

    torch.set_num_threads(1)
    {"baseline": run_baseline, "a1": select_a1, "a1-test": test_a1, "report": report}[args.phase]()


if __name__ == "__main__":
    main()
