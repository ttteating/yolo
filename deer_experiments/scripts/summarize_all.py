"""Recursively audit saved experiments and summarize comparable seed groups; no torch required."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import yaml

from experiment_results import HEADERS, METRICS, TUNING_KEYS, report_row

ROOT = Path(__file__).resolve().parents[1]
# Machine and output paths do not define the training recipe. All saved controls do.
IGNORED = {"seed", "seeds", "device", "workers", "project", "name", "save_dir", "model", "data",
           "verbose", "plots", "save", "save_period", "exist_ok", "pretrained", "resume",
           "mode", "task", "profile", "cache"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def curve_info(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(stream)]
    points = []
    for row in rows:
        try:
            epoch, score = int(float(row["epoch"])), float(row[METRICS["map50-95"]])
            if math.isfinite(score):
                points.append((epoch, score))
        except (KeyError, ValueError):
            continue
    if not points:
        return {}
    best = max(points, key=lambda p: (p[1], p[0]))
    return {"curve_epochs": points[-1][0], "curve_best_epoch": best[0],
            "curve_best_map50_95": best[1], "last_map50_95": points[-1][1],
            "best_minus_last": best[1] - points[-1][1]}


def collect(project):
    runs, issues, copies, seen = [], [], [], {}
    for path in sorted(project.rglob("summary.json")):
        try:
            report = read_json(path)
            meta_path = path.parent / "experiment.json"
            meta = read_json(meta_path) if meta_path.is_file() else {}
            row = report_row(report, meta)
            for key in METRICS:
                if not isinstance(row[key], (int, float)) or not math.isfinite(row[key]) or not 0 <= row[key] <= 1:
                    raise ValueError(f"Invalid metric {key}: {row[key]}")
            if type(row["seed"]) is not int:
                raise ValueError("Missing integer seed")
            original = report.get("run_dir") or report["row"].get("run_dir")
            # Exact same report at the same original location is an archive copy.
            fingerprint = digest(report)
            if original and fingerprint in seen:
                copies.append({"copy": str(path.parent), "kept": seen[fingerprint]})
                continue
            if original:
                seen[fingerprint] = str(path.parent)
            settings = dict(meta.get("trainer_parameters", {}))
            settings.update(report.get("training_args", {}))
            recipe_settings = {k: v for k, v in settings.items() if k not in IGNORED}
            recipe_settings.update({k: row.get(k) for k in TUNING_KEYS if k not in IGNORED})
            recipe = {"experiment": report.get("experiment"), "scene": report.get("data"),
                      "architecture": row["architecture"], "weights_sha256": row["weights_sha256"],
                      "dataset_sha256": row["dataset_sha256"], "model_sha256": row["model_sha256"],
                      "requested_epochs": row["requested_epochs"],
                      "metric_source": report.get("metric_source"), "settings": recipe_settings}
            model_source = path.parent / "model_source.yaml"
            if model_source.is_file():
                # YAML values, rather than line endings/comments, define architecture.
                recipe["model_sha256"] = "yaml-values:" + digest(yaml.safe_load(model_source.read_text(encoding="utf-8-sig")))
            recipe["actual_optimizer"] = row["actual_optimizer"]
            missing = [k for k in ("architecture", "weights_sha256", "dataset_sha256", "requested_epochs")
                       if recipe[k] is None]
            # Unknown provenance cannot be assumed identical across runs.
            if missing:
                recipe["unknown_provenance_run"] = str(path.parent)
            group = digest(recipe)[:16]
            curves = curve_info(path.parent / "results.csv")
            status = "complete" if row["epoch"] == row["requested_epochs"] else "short_run"
            patience = settings.get("patience", row.get("patience"))
            if (status == "short_run" and type(patience) is int and patience > 0
                    and type(row["epoch"]) is int and type(row["best_epoch"]) is int
                    and type(row["requested_epochs"]) is int
                    and row["best_epoch"] > 0 and row["epoch"] < row["requested_epochs"]
                    and row["epoch"] - row["best_epoch"] >= patience):
                status = "early_stop_inferred"
            if curves and curves["curve_epochs"] != row["epoch"]:
                status = "summary_curve_mismatch"
            timestamps = re.findall(r"\d{8}_\d{6}(?:_\d{6})?", str(original or path.parent))
            runs.append({**row, **curves, "group": group, "experiment": report.get("experiment"),
                         "speed_context": json.dumps(report.get("speed_context"), ensure_ascii=False, sort_keys=True),
                         "status": status, "selected": False, "selection_note": "",
                         "local_run_dir": str(path.parent.resolve()), "original_run_dir": original,
                         "timestamp": timestamps[-1] if timestamps else "", "recipe": recipe,
                         "missing_provenance": ",".join(missing)})
        except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
            issues.append({"path": str(path), "reason": str(exc)})
    for path in sorted(project.rglob("results.csv")):
        if not (path.parent / "summary.json").is_file():
            issues.append({"path": str(path.parent), "reason": "results.csv exists without summary.json; excluded"})
    return runs, issues, copies


def select_runs(runs, repeats="latest"):
    buckets = {}
    for run in runs:
        if run["status"] not in {"complete", "early_stop_inferred"}:
            run["selection_note"] = run["status"]
            continue
        buckets.setdefault((run["group"], run["seed"]), []).append(run)
    for items in buckets.values():
        if len(items) == 1:
            items[0].update(selected=True, selection_note="only run")
        elif repeats == "exclude" or any(not r["timestamp"] for r in items):
            for item in items:
                item["selection_note"] = "repeated seed excluded"
        else:
            newest = max(r["timestamp"] for r in items)
            candidates = [r for r in items if r["timestamp"] == newest]
            for item in items:
                item["selection_note"] = "older repeated seed" if len(candidates) == 1 else "ambiguous timestamp excluded"
            if len(candidates) == 1:
                candidates[0].update(selected=True, selection_note="latest repeated seed; not best metric")


def group_statistics(runs):
    groups = {}
    for run in runs:
        if run["selected"]:
            groups.setdefault(run["group"], []).append(run)
    output = []
    for group, items in sorted(groups.items()):
        first = items[0]
        row = {"group": group, "实验模型": first["实验模型"], "场景": first["场景"],
               "n_seeds": len(items), "seeds": ",".join(str(r["seed"]) for r in sorted(items, key=lambda r: r["seed"])),
               **{k: first[k] for k in ("requested_epochs", "optimizer", "lr0", "batch", "imgsz", "amp", "architecture")}}
        for metric in METRICS:
            values = [r[metric] for r in items]
            row[f"{metric}_mean"] = statistics.mean(values)
            row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
        output.append(row)
    return output


def export(project, output, repeats="latest"):
    runs, issues, copies = collect(project)
    select_runs(runs, repeats)
    stats = group_statistics(runs)
    output.mkdir(parents=True, exist_ok=True)
    extra = ["group", "experiment", "status", "selected", "selection_note", "local_run_dir",
             "original_run_dir", "missing_provenance", "curve_epochs", "curve_best_epoch",
             "curve_best_map50_95", "last_map50_95", "best_minus_last", "speed_context"]
    write_csv(output / "all_runs.csv", runs, list(HEADERS) + extra)
    write_csv(output / "selected_runs.csv", [r for r in runs if r["selected"]], list(HEADERS) + extra)
    fields = ["group", "实验模型", "场景", "n_seeds", "seeds", "requested_epochs", "optimizer", "lr0",
              "batch", "imgsz", "amp", "architecture"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")]
    write_csv(output / "seed_statistics.csv", stats, fields)
    write_csv(output / "issues.csv", issues, ["path", "reason"])
    write_csv(output / "duplicate_copies.csv", copies, ["copy", "kept"])
    provenance = {r["group"]: r["recipe"] for r in runs}
    (output / "groups.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 实验结果汇总", "", f"扫描目录：{project}", "",
             f"独立记录 {len(runs)} 条；重复拷贝 {len(copies)} 条；纳入统计 {sum(r['selected'] for r in runs)} 条；待核查 {len(issues)} 条。", "",
             "同模型、场景、权重、数据 YAML、训练配方和预算分组；不同配置分别统计。",
             f"同组同种子重复策略：{repeats}（latest 按记录中的运行时间选择，不按精度挑选；时间不明或并列则排除）。",
             "纳入跑满预算的记录，以及有摘要、启用早停且末轮距最佳轮达到 patience 的记录（标为 early_stop_inferred）。",
             "早停状态由保存信息推断；有曲线时必须与摘要轮数一致。其他短跑保留在明细、不统计。",
             "缺少关键来源信息的实验单独分组。单种子不计算标准差。", "",
             "|模型|场景|分组|种子|轮数|学习率|mAP50 均值±样本标准差|mAP50-95 均值±样本标准差|",
             "|---|---|---|---|---|---|---|---|"]
    for row in stats:
        values = []
        for m in ("map50", "map50-95"):
            std = row[f"{m}_std"]
            values.append(f"{row[f'{m}_mean']:.4f}" + (f" ± {std:.4f}" if std is not None else "（单种子）"))
        lines.append(f"|{row['实验模型']}|{row['场景']}|{row['group']}|{row['seeds']}|{row['requested_epochs']}|{row['lr0']}|{values[0]}|{values[1]}|")
    lines.extend(["", "曲线明细包含最佳轮、最后一轮 mAP50-95 及两者差值；该差值不能单独证明过拟合。",
                  "精度均为验证集结果，尺度0–1。数据仅核对已保存的 YAML 哈希，未重新核验图片和标注。",
                  "耗时与速度保留在逐次明细中；不同硬件和精度模式的速度不合并平均。",
                  "分组的全部设置见 groups.json；未生成 summary.json 的训练列在 issues.csv。"])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Runs={len(runs)}, copies={len(copies)}, selected={sum(r['selected'] for r in runs)}, issues={len(issues)}")
    print(f"Report: {output / 'report.md'}")
    return runs, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="runs")
    parser.add_argument("--output", default="reports/experiments")
    parser.add_argument("--repeats", choices=("latest", "exclude"), default="latest")
    args = parser.parse_args()
    export((ROOT / args.project).resolve(), (ROOT / args.output).resolve(), args.repeats)


if __name__ == "__main__":
    main()
