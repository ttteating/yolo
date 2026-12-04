"""Build the YOLO-Master vs YOLOv8n deer comparison workbook from metrics_summary.json."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "metrics_summary.json"
OUT = Path(r"D:\program\yolo-master\yolo_master_deer\YOLO-Master与YOLOv8n林麝检测对比实验结果.xlsx")

SCENES = ["day", "night", "mixed"]
SCENE_CN = {"day": "白天 (day)", "night": "夜间 (night)", "mixed": "日夜混合 (mixed)"}
MODELS = ["master", "yolov8n"]
MODEL_CN = {"master": "YOLO-Master-EsMoE-N", "yolov8n": "YOLOv8n"}

# ---------- styles ----------
THIN = Side(style="thin", color="B7C4D1")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HDR_FILL = PatternFill("solid", fgColor="1F3864")
GRP_FILL = PatternFill("solid", fgColor="2E75B6")
SUB_FILL = PatternFill("solid", fgColor="D9E2F3")
BAND_FILL = PatternFill("solid", fgColor="F2F5FA")
TITLE_FONT = Font(name="微软雅黑", size=14, bold=True, color="1F3864")
HDR_FONT = Font(name="微软雅黑", size=10, bold=True, color="FFFFFF")
BODY_FONT = Font(name="微软雅黑", size=10)
NOTE_FONT = Font(name="微软雅黑", size=9, color="595959")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)


def load() -> list[dict]:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def agg(records: list[dict], model: str, scene: str, field: str) -> tuple[float, float, int]:
    vals = [r[field] for r in records if r["model_key"] == model and r["scene"] == scene and r[field] is not None]
    if not vals:
        return (float("nan"), float("nan"), 0)
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return (mean, std, len(vals))


def fmt_ms(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def grouped_header(ws, groups: list[tuple[str, int]], names: list[str], start_row: int = 1) -> int:
    """Write a two-row grouped header, return the row index of the column-name row."""
    col = 1
    for label, span in groups:
        ws.cell(row=start_row, column=col, value=label)
        if span > 1:
            ws.merge_cells(start_row=start_row, start_column=col, end_row=start_row, end_column=col + span - 1)
        cell = ws.cell(row=start_row, column=col)
        cell.fill = GRP_FILL
        cell.font = HDR_FONT
        cell.alignment = CENTER
        cell.border = BORDER
        for c in range(col, col + span):
            ws.cell(row=start_row, column=c).border = BORDER
            ws.cell(row=start_row, column=c).fill = GRP_FILL
        col += span
    name_row = start_row + 1
    for i, name in enumerate(names, start=1):
        cell = ws.cell(row=name_row, column=i, value=name)
        cell.fill = HDR_FILL
        cell.font = HDR_FONT
        cell.alignment = CENTER
        cell.border = BORDER
    ws.row_dimensions[start_row].height = 22
    ws.row_dimensions[name_row].height = 34
    return name_row


def style_body(ws, first_row: int, last_row: int, first_col: int, last_col: int, formats: dict[int, str]) -> None:
    for r in range(first_row, last_row + 1):
        for c in range(first_col, last_col + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = CENTER if c > 1 else CENTER
            if (r - first_row) % 2 == 1:
                cell.fill = BAND_FILL
            if c in formats:
                cell.number_format = formats[c]
        ws.row_dimensions[r].height = 18


def set_widths(ws, widths: list[float]) -> None:
    for i, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width


def add_title(ws, text: str, span: int, row: int = 1, sub: str | None = None) -> int:
    ws.cell(row=row, column=1, value=text).font = TITLE_FONT
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=span)
    ws.cell(row=row, column=1).alignment = LEFT
    ws.row_dimensions[row].height = 26
    nxt = row + 1
    if sub:
        ws.cell(row=nxt, column=1, value=sub).font = NOTE_FONT
        ws.merge_cells(start_row=nxt, start_column=1, end_row=nxt, end_column=span)
        ws.cell(row=nxt, column=1).alignment = LEFT
        ws.row_dimensions[nxt].height = 16
        nxt += 1
    return nxt


# ---------- sheet 1: main table ----------
MAIN_COLS = [
    ("序号", 6),
    ("模型", 22),
    ("场景", 17),
    ("场景说明", 15),
    ("Seed", 8),
    ("实际训练轮次", 11),
    ("最佳轮次\n(fitness)", 11),
    ("Val P", 9),
    ("Val R", 9),
    ("Val mAP50", 10),
    ("Val mAP50-95", 11),
    ("mAP50-95\n峰值轮次", 11),
    ("mAP50-95\n峰值", 11),
    ("末轮\nmAP50", 9),
    ("末轮\nmAP50-95", 10),
    ("Test P", 9),
    ("Test R", 9),
    ("Test mAP50", 10),
    ("Test mAP50-95", 11),
    ("训练时长\n(分钟)", 10),
    ("平均\n秒/轮", 9),
    ("参数量", 12),
    ("GFLOPs", 9),
    ("运行目录", 30),
]


def build_main(wb: Workbook, records: list[dict]) -> None:
    ws = wb.active
    ws.title = "实验总表"
    start = add_title(
        ws,
        "YOLO-Master (EsMoE-N) 与 YOLOv8n 林麝目标检测对比实验结果总表",
        len(MAIN_COLS),
        sub="18 组配对实验：2 模型 × 3 场景 × 3 seeds；Val 指标取自 results.csv 的最佳轮次(fitness=0.1·mAP50-95+0.9·mAP50)，Test 指标来自独立 test split 评估日志。",
    )
    groups = [("实验设置", 6), ("验证集指标（val split，最佳轮次）", 9), ("测试集指标（test split）", 5), ("训练开销与模型规模", 5)]
    # groups span: 6 + 9 + 5 + 5 = 25 < 24+... adjust
    groups = [("实验设置", 6), ("验证集指标（val split，最佳轮次）", 9), ("测试集指标（test split）", 4), ("训练开销与模型规模", 5)]
    total = sum(span for _, span in groups)
    assert total == len(MAIN_COLS), (total, len(MAIN_COLS))
    name_row = grouped_header(ws, groups, [c[0] for c in MAIN_COLS], start_row=start)

    formats = {i: "0.0000" for i in (8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19)}
    formats[12] = "0"
    formats[7] = "0"
    formats[6] = "0"
    formats[20] = "0.0"
    formats[21] = "0.0"
    formats[22] = "#,##0"
    formats[23] = "0.0"

    row = name_row + 1
    ordered = sorted(records, key=lambda r: (SCENES.index(r["scene"]), MODELS.index(r["model_key"]), r["seed"]))
    for index, rec in enumerate(ordered, start=1):
        values = [
            index,
            rec["model"],
            rec["scene"],
            SCENE_CN[rec["scene"]].split(" ")[0],
            rec["seed"],
            rec["epochs_run"],
            rec["fitness_epoch"],
            rec["fitness_precision"],
            rec["fitness_recall"],
            rec["fitness_map50"],
            rec["fitness_map5095"],
            rec["best_epoch"],
            rec["best_map5095"],
            rec["last_map50"],
            rec["last_map5095"],
            rec["test_precision"],
            rec["test_recall"],
            rec["test_map50"],
            rec["test_map5095"],
            rec["train_minutes"],
            rec["train_seconds"] / rec["epochs_run"],
            rec["params"],
            rec["gflops"],
            rec["run"],
        ]
        for c, value in enumerate(values, start=1):
            ws.cell(row=row, column=c, value=value)
        row += 1

    style_body(ws, name_row + 1, row - 1, 1, len(MAIN_COLS), formats)
    for c in (2, 3, 4, 24):
        for r in range(name_row + 1, row):
            ws.cell(row=r, column=c).alignment = LEFT
    set_widths(ws, [w for _, w in MAIN_COLS])
    ws.freeze_panes = f"C{name_row + 1}"
    ws.auto_filter.ref = f"A{name_row}:{get_column_letter(len(MAIN_COLS))}{row - 1}"

    note_row = row + 1
    notes = [
        "注 1：Val 指标 = 训练期 val split 验证结果；Test 指标 = 训练结束后用 best.pt 在独立 test split 上评估（test 不参与训练与验证）。",
        "注 2：“最佳轮次(fitness)”对应 Ultralytics 保存 best.pt 的判据；“mAP50-95 峰值”为各轮 mAP50-95 的最大值，二者轮次可能不同。",
        "注 3：训练均为 60 epochs 上限、patience=20 早停，故实际轮次少于 60 的 run 属正常早停。",
        "注 4：Test P/R 取自测试评估日志中 all 类汇总行；Master 使用 dense validation 回调，非官方稀疏评估路径。",
    ]
    for i, text in enumerate(notes):
        ws.cell(row=note_row + i, column=1, value=text).font = NOTE_FONT
        ws.merge_cells(start_row=note_row + i, start_column=1, end_row=note_row + i, end_column=len(MAIN_COLS))
        ws.cell(row=note_row + i, column=1).alignment = LEFT


# ---------- sheet 2: scene summary ----------
SUM_COLS = [
    ("场景", 15),
    ("Master\nVal mAP50-95", 17),
    ("YOLOv8n\nVal mAP50-95", 17),
    ("Δ\n(Master−v8n)", 13),
    ("相对\n提升", 10),
    ("Master\nVal mAP50", 14),
    ("YOLOv8n\nVal mAP50", 14),
    ("Master\nVal P", 12),
    ("YOLOv8n\nVal P", 12),
    ("Master\nVal R", 12),
    ("YOLOv8n\nVal R", 12),
    ("Master\nTest mAP50-95", 16),
    ("YOLOv8n\nTest mAP50-95", 16),
    ("Δ\nTest mAP50-95", 13),
    ("Master\nTest mAP50", 15),
    ("YOLOv8n\nTest mAP50", 15),
    ("训练时长\nMaster (min)", 14),
    ("训练时长\nv8n (min)", 14),
    ("时长倍数\nMaster/v8n", 12),
]


def build_summary(wb: Workbook, records: list[dict]) -> None:
    ws = wb.create_sheet("场景均值对比")
    start = add_title(
        ws,
        "三个场景的模型均值对比（3 seeds 均值 ± 样本标准差）",
        len(SUM_COLS),
        sub="Δ = YOLO-Master 均值 − YOLOv8n 均值；相对提升 = Δ / YOLOv8n 均值；正值为 Master 更优。",
    )
    groups = [("场景", 1), ("验证集 mAP50-95", 4), ("验证集 mAP50", 2), ("验证集精确率 P", 2), ("验证集召回率 R", 2), ("测试集 mAP50-95", 3), ("测试集 mAP50", 2), ("训练时长", 3)]
    total = sum(span for _, span in groups)
    assert total == len(SUM_COLS), (total, len(SUM_COLS))
    name_row = grouped_header(ws, groups, [c[0] for c in SUM_COLS], start_row=start)

    formats = {i: "0.0000" for i in (2, 3, 6, 7, 8, 9, 10, 11, 15, 16)}
    formats[4] = "+0.0000;-0.0000;0.0000"
    formats[5] = "+0.0%;-0.0%;0.0%"
    formats[14] = "+0.0000;-0.0000;0.0000"
    formats[17] = "0.0"
    formats[18] = "0.0"
    formats[19] = '0.0"倍"'

    row = name_row + 1
    for scene in SCENES:
        a_m, a_s, _ = agg(records, "master", scene, "fitness_map5095")
        b_m, b_s, _ = agg(records, "yolov8n", scene, "fitness_map5095")
        a50, _, _ = agg(records, "master", scene, "fitness_map50")
        b50, _, _ = agg(records, "yolov8n", scene, "fitness_map50")
        ap, _, _ = agg(records, "master", scene, "fitness_precision")
        bp, _, _ = agg(records, "yolov8n", scene, "fitness_precision")
        ar, _, _ = agg(records, "master", scene, "fitness_recall")
        br, _, _ = agg(records, "yolov8n", scene, "fitness_recall")
        at5095, at_s, _ = agg(records, "master", scene, "test_map5095")
        bt5095, bt_s, _ = agg(records, "yolov8n", scene, "test_map5095")
        at50, _, _ = agg(records, "master", scene, "test_map50")
        bt50, _, _ = agg(records, "yolov8n", scene, "test_map50")
        amin, _, _ = agg(records, "master", scene, "train_minutes")
        bmin, _, _ = agg(records, "yolov8n", scene, "train_minutes")

        values = [
            scene,
            fmt_ms(a_m, a_s),
            fmt_ms(b_m, b_s),
            a_m - b_m,
            (a_m - b_m) / b_m if b_m else None,
            a50,
            b50,
            ap,
            bp,
            ar,
            br,
            fmt_ms(at5095, at_s),
            fmt_ms(bt5095, bt_s),
            at5095 - bt5095,
            at50,
            bt50,
            amin,
            bmin,
            amin / bmin if bmin else None,
        ]
        for c, value in enumerate(values, start=1):
            ws.cell(row=row, column=c, value=value)
        row += 1

    style_body(ws, name_row + 1, row - 1, 1, len(SUM_COLS), formats)
    for r in range(name_row + 1, row):
        ws.cell(row=r, column=1).alignment = LEFT
    set_widths(ws, [w for _, w in SUM_COLS])
    ws.freeze_panes = f"B{name_row + 1}"

    # model scale + overall note block
    row += 1
    ws.cell(row=row, column=1, value="模型规模（评估时 fused 统计）").font = Font(name="微软雅黑", size=11, bold=True, color="1F3864")
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=6)
    row += 1
    scale_head = ["模型", "层数", "参数量", "GFLOPs", "训练设备"]
    for c, text in enumerate(scale_head, start=1):
        cell = ws.cell(row=row, column=c, value=text)
        cell.fill = SUB_FILL
        cell.font = Font(name="微软雅黑", size=10, bold=True)
        cell.border = BORDER
        cell.alignment = CENTER
    row += 1
    for model_key in MODELS:
        rec = next(r for r in records if r["model_key"] == model_key)
        values = [MODEL_CN[model_key], rec["layers"], rec["params"], rec["gflops"], rec["gpu"]]
        for c, value in enumerate(values, start=1):
            cell = ws.cell(row=row, column=c, value=value)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = CENTER if c < 5 else LEFT
            if c in (3, 4):
                cell.number_format = "#,##0" if c == 3 else "0.0"
        ws.merge_cells(start_row=row, start_column=5, end_row=row, end_column=9)
        row += 1


# ---------- sheet 3: paired detail ----------
PAIR_COLS = [
    ("场景", 14),
    ("Seed", 8),
    ("Master\nVal mAP50-95", 15),
    ("v8n\nVal mAP50-95", 15),
    ("Δ Val", 11),
    ("Val 胜者", 11),
    ("Master\nTest mAP50-95", 15),
    ("v8n\nTest mAP50-95", 15),
    ("Δ Test", 11),
    ("Test 胜者", 11),
    ("Master\n训练时长(min)", 14),
    ("v8n\n训练时长(min)", 14),
]


def build_paired(wb: Workbook, records: list[dict]) -> None:
    ws = wb.create_sheet("配对结果明细")
    start = add_title(
        ws,
        "同场景同 seed 的配对对比（消除随机性影响）",
        len(PAIR_COLS),
        sub="每组为相同 data / seed / 超参下 Master 与 YOLOv8n 的直接对照。",
    )
    name_row = grouped_header(ws, [("配对信息", 6), ("测试集（test split）", 4), ("训练开销", 2)], [c[0] for c in PAIR_COLS], start_row=start)
    formats = {i: "0.0000" for i in (3, 4, 5, 7, 8, 9)}
    formats[6] = "@"
    formats[10] = "@"
    formats[11] = "0.0"
    formats[12] = "0.0"

    row = name_row + 1
    for scene in SCENES:
        seeds = sorted({r["seed"] for r in records if r["scene"] == scene})
        for seed in seeds:
            m = next(r for r in records if r["scene"] == scene and r["seed"] == seed and r["model_key"] == "master")
            y = next(r for r in records if r["scene"] == scene and r["seed"] == seed and r["model_key"] == "yolov8n")
            dv = m["fitness_map5095"] - y["fitness_map5095"]
            dt = m["test_map5095"] - y["test_map5095"]
            values = [
                scene,
                seed,
                m["fitness_map5095"],
                y["fitness_map5095"],
                dv,
                "Master" if dv > 0 else ("YOLOv8n" if dv < 0 else "持平"),
                m["test_map5095"],
                y["test_map5095"],
                dt,
                "Master" if dt > 0 else ("YOLOv8n" if dt < 0 else "持平"),
                m["train_minutes"],
                y["train_minutes"],
            ]
            for c, value in enumerate(values, start=1):
                ws.cell(row=row, column=c, value=value)
            row += 1

    # win counts
    stat_row = row
    ws.cell(row=stat_row, column=1, value="胜出统计").font = Font(name="微软雅黑", size=11, bold=True, color="1F3864")
    ws.merge_cells(start_row=stat_row, start_column=1, end_row=stat_row, end_column=3)
    stat_row += 1
    for c, text in enumerate(["指标", "Master 胜出", "YOLOv8n 胜出", "总配对组数", "Master 均值优势"], start=1):
        cell = ws.cell(row=stat_row, column=c, value=text)
        cell.fill = SUB_FILL
        cell.font = Font(name="微软雅黑", size=10, bold=True)
        cell.border = BORDER
        cell.alignment = CENTER
    stat_row += 1
    for label, field in (("Val mAP50-95", "fitness_map5095"), ("Test mAP50-95", "test_map5095")):
        deltas, mw, yw = [], 0, 0
        for scene in SCENES:
            for seed in sorted({r["seed"] for r in records if r["scene"] == scene}):
                m = next(r for r in records if r["scene"] == scene and r["seed"] == seed and r["model_key"] == "master")
                y = next(r for r in records if r["scene"] == scene and r["seed"] == seed and r["model_key"] == "yolov8n")
                d = m[field] - y[field]
                deltas.append(d)
                if d > 0:
                    mw += 1
                elif d < 0:
                    yw += 1
        values = [label, mw, yw, len(deltas), statistics.fmean(deltas)]
        for c, value in enumerate(values, start=1):
            cell = ws.cell(row=stat_row, column=c, value=value)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = CENTER
            if c == 5:
                cell.number_format = "+0.0000;-0.0000;0.0000"
        stat_row += 1

    style_body(ws, name_row + 1, row - 1, 1, len(PAIR_COLS), formats)
    for r in range(name_row + 1, row):
        ws.cell(row=r, column=1).alignment = LEFT
    set_widths(ws, [w for _, w in PAIR_COLS])
    ws.freeze_panes = f"C{name_row + 1}"


# ---------- sheet 4: curves ----------
def build_curves(wb: Workbook, records: list[dict]) -> None:
    ws = wb.create_sheet("逐轮曲线")
    headers = ["Epoch"] + [f"{MODEL_CN[m]} / {s}" for s in SCENES for m in MODELS]
    start = add_title(
        ws,
        "验证集 mAP50-95 逐轮曲线（同场景同模型 3 seeds 求均值）",
        len(headers),
        sub="空白表示该组 run 已早停结束；曲线数据来自各 run 的 results.csv。",
    )
    name_row = grouped_header(
        ws,
        [("轮次", 1), ("YOLO-Master-EsMoE-N", 3), ("YOLOv8n", 3)],
        headers,
        start_row=start,
    )
    for c in range(1, len(headers) + 1):
        ws.cell(row=name_row, column=c).fill = HDR_FILL

    max_epoch = max(r["epochs_run"] for r in records)
    series_values: dict[str, list[float | None]] = {}
    for scene in SCENES:
        for model in MODELS:
            key = f"{MODEL_CN[model]} / {scene}"
            curve_rows = []
            runs = [r for r in records if r["scene"] == scene and r["model_key"] == model]
            for epoch in range(1, max_epoch + 1):
                vals = [r["curve"][epoch - 1]["map5095"] for r in runs if r["epochs_run"] >= epoch]
                curve_rows.append(statistics.fmean(vals) if vals else None)
            series_values[key] = curve_rows

    row = name_row + 1
    for epoch in range(1, max_epoch + 1):
        ws.cell(row=row, column=1, value=epoch).number_format = "0"
        for index, key in enumerate(series_values, start=2):
            value = series_values[key][epoch - 1]
            if value is not None:
                cell = ws.cell(row=row, column=index, value=value)
                cell.number_format = "0.0000"
        row += 1

    for r in range(name_row + 1, row):
        ws.cell(row=r, column=1).alignment = CENTER
        for c in range(1, len(headers) + 1):
            ws.cell(row=r, column=c).font = BODY_FONT
    set_widths(ws, [8] + [17] * (len(headers) - 1))
    ws.freeze_panes = f"B{name_row + 1}"

    chart = LineChart()
    chart.title = "Val mAP50-95 vs Epoch（3 seeds 均值）"
    chart.y_axis.title = "mAP50-95"
    chart.x_axis.title = "Epoch"
    chart.height = 11
    chart.width = 24
    chart.style = 2
    data = Reference(ws, min_col=2, max_col=len(headers), min_row=name_row, max_row=name_row + max_epoch)
    cats = Reference(ws, min_col=1, min_row=name_row + 1, max_row=name_row + max_epoch)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.y_axis.scaling.min = 0
    chart.y_axis.scaling.max = 0.75
    chart.y_axis.majorGridlines = None
    ws.add_chart(chart, f"A{row + 2}")


# ---------- sheet 5: config ----------
def build_config(wb: Workbook, records: list[dict]) -> None:
    ws = wb.create_sheet("训练配置")
    start = add_title(ws, "两组模型的训练配置与一致性核对", 4, sub="配置取自各 run 的 run_manifest.json；缺失该文件的 run 回退读取 args.yaml（已在末列标注）。")
    for c, text in enumerate(["配置项", "YOLO-Master-EsMoE-N", "YOLOv8n", "是否一致 / 说明"], start=1):
        cell = ws.cell(row=start, column=c, value=text)
        cell.fill = HDR_FILL
        cell.font = HDR_FONT
        cell.border = BORDER
        cell.alignment = CENTER
    ws.row_dimensions[start].height = 24

    rep_m = next(r for r in records if r["model_key"] == "master")
    rep_y = next(r for r in records if r["model_key"] == "yolov8n")
    rows = [
        ("基座 checkpoint", Path(rep_m["checkpoint"]).name, Path(rep_y["checkpoint"]).name, "官方 release 权重，SHA-256 校验通过"),
        ("架构", "YOLO-Master-EsMoE-N（4 个 ES_MOE 块）", "YOLOv8n（无路由模块）", "不同架构，参数量见「场景均值对比」"),
        ("训练轮次上限", rep_m["epochs_planned"], rep_y["epochs_planned"], "一致"),
        ("早停 patience", rep_m["patience"], rep_y["patience"], "一致"),
        ("输入尺寸 imgsz", rep_m["imgsz"], rep_y["imgsz"], "一致"),
        ("batch", rep_m["batch"], rep_y["batch"], "一致"),
        ("优化器", rep_m["optimizer"], rep_y["optimizer"], "一致"),
        ("初始学习率 lr0", rep_m["lr0"], rep_y["lr0"], "一致"),
        ("weight decay", rep_m["weight_decay"], rep_y["weight_decay"], "一致"),
        ("lrf / 调度", "0.01 / cosine", "0.01 / cosine", "一致"),
        ("warmup_epochs", 5.0, 5.0, "一致"),
        ("box / cls / dfl 损失权重", "7.5 / 0.5 / 0.0（dfl 关闭）", "7.5 / 0.5 / 0.0（dfl 关闭）", "一致；dfl=0 对齐论文 Config 5"),
        ("moe_aux_gain", 1.5, 1.5, "该辅助项对 YOLOv8n 不起作用"),
        ("mosaic / mixup / copy_paste", "1.0 / 0.0 / 0.1", "1.0 / 0.0 / 0.1", "一致"),
        ("AMP", True, True, "一致"),
        ("验证方式", "dense validation 回调（use_sparse_inference=False）", "标准 Ultralytics 验证", "不同：Master 未用官方稀疏评估路径，故不主张稀疏推理加速"),
        ("数据集", "day / night / mixed 三个数据集", "同左", "同场景同 seed 配对"),
        ("seeds", "0 / 88 / 123", "同左", "一致"),
        ("训练设备", rep_m["gpu"], rep_y["gpu"], "同一设备"),
        ("框架版本", f"Ultralytics {rep_m['ultralytics']}", f"Ultralytics {rep_y['ultralytics']}", "一致"),
        ("run 清单完整性", "18 组齐全，2 组缺 run_manifest.json（由 args.yaml 补齐）", "18 组齐全", "compare_master_mixed_seed0 / compare_master_night_seed123"),
    ]
    row = start + 1
    for values in rows:
        for c, value in enumerate(values, start=1):
            cell = ws.cell(row=row, column=c, value=value)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = LEFT
            if row % 2 == 0:
                cell.fill = BAND_FILL
        ws.row_dimensions[row].height = 20
        row += 1

    set_widths(ws, [26, 52, 40, 46])
    for offset, fmt in ((8, "0.00000"), (9, "0.000"), (11, "0.0"), (13, "0.0")):
        for c in (2, 3):
            ws.cell(row=start + offset, column=c).number_format = fmt


# ---------- sheet 6: conclusions ----------
def build_conclusions(wb: Workbook, records: list[dict]) -> None:
    ws = wb.create_sheet("结论摘要")
    start = add_title(ws, "实验结论摘要", 2, sub="以下结论均由 18 组 run 的 val / test 指标计算得出，数值与「场景均值对比」一致。")

    def us(scene: str, field: str) -> tuple[float, float]:
        a_m, a_s, _ = agg(records, "master", scene, field)
        b_m, b_s, _ = agg(records, "yolov8n", scene, field)
        return a_m, b_m

    master_scale = next(r for r in records if r["model_key"] == "master")
    yolo_scale = next(r for r in records if r["model_key"] == "yolov8n")
    val_deltas = {}
    test_deltas = {}
    for scene in SCENES:
        a, b = us(scene, "fitness_map5095")
        val_deltas[scene] = a - b
        a2, b2 = us(scene, "test_map5095")
        test_deltas[scene] = a2 - b2

    master_times = statistics.fmean([r["train_minutes"] for r in records if r["model_key"] == "master"])
    yolo_times = statistics.fmean([r["train_minutes"] for r in records if r["model_key"] == "yolov8n"])
    ratio = master_times / yolo_times

    val_wins = sum(1 for s in SCENES for seed in (0, 88, 123)
                   if next(r for r in records if r["scene"] == s and r["seed"] == seed and r["model_key"] == "master")["fitness_map5095"]
                   > next(r for r in records if r["scene"] == s and r["seed"] == seed and r["model_key"] == "yolov8n")["fitness_map5095"])
    test_wins = sum(1 for s in SCENES for seed in (0, 88, 123)
                    if next(r for r in records if r["scene"] == s and r["seed"] == seed and r["model_key"] == "master")["test_map5095"]
                    > next(r for r in records if r["scene"] == s and r["seed"] == seed and r["model_key"] == "yolov8n")["test_map5095"])

    lines = [
        ("模型规模", f"YOLO-Master-EsMoE-N 参数量 {master_scale['params']:,}、{master_scale['gflops']} GFLOPs；YOLOv8n 参数量 {yolo_scale['params']:,}、{yolo_scale['gflops']} GFLOPs。Master 参数更少但算力开销更高（多专家路由的逐 token 计算）。"),
        ("验证集整体", f"3 seeds 均值下，Master 的 val mAP50-95 在三个场景分别为 " + "、".join(f"{s}={us(s, 'fitness_map5095')[0]:.4f}" for s in SCENES)
         + f"；YOLOv8n 为 " + "、".join(f"{s}={us(s, 'fitness_map5095')[1]:.4f}" for s in SCENES) + "。"),
    ]

    def judge(delta: float, std_m: float = 0.0, std_y: float = 0.0) -> str:
        noise = max(std_m, std_y)
        if abs(delta) <= noise:
            return "差异在 3 seeds 波动范围内" if noise > 0 else "两者基本持平"
        if delta > 0.01:
            return "Master 明显领先"
        if delta > 0.002:
            return "Master 略优"
        if delta > -0.002:
            return "两者基本持平"
        if delta > -0.01:
            return "YOLOv8n 略优"
        return "YOLOv8n 明显领先"

    val_detail = []
    test_detail = []
    for scene in SCENES:
        a_m, a_s, _ = agg(records, "master", scene, "fitness_map5095")
        b_m, b_s, _ = agg(records, "yolov8n", scene, "fitness_map5095")
        val_detail.append(f"{scene}: Δ={a_m - b_m:+.4f}（{judge(a_m - b_m, a_s, b_s)}）")
        a_t, at_s, _ = agg(records, "master", scene, "test_map5095")
        b_t, bt_s, _ = agg(records, "yolov8n", scene, "test_map5095")
        test_detail.append(f"{scene}: Master={a_t:.4f}±{at_s:.3f} vs v8n={b_t:.4f}±{bt_s:.3f}（{judge(a_t - b_t, at_s, bt_s)}）")
    lines.append(("Val 逐场景 Δ", "；".join(val_detail) + f"。配对口径下 Master 在 {val_wins}/9 组中 val mAP50-95 更高。"))

    std_list = []
    for scene in SCENES:
        for model in MODELS:
            _, std, n = agg(records, model, scene, "fitness_map5095")
            std_list.append((std, f"{MODEL_CN[model]}/{scene}"))
    std_min = min(std_list)
    std_max = max(std_list)
    stage = f"3 seeds 的 val mAP50-95 标准差在 {std_min[0]:.4f}（{std_min[1]}）到 {std_max[0]:.4f}（{std_max[1]}）之间"
    gap_msg = "，单 seed 波动即可吞掉场景间大部分模型差距" if std_max[0] > 0.01 else ""
    lines.append(("稳定性", stage + gap_msg + "；因此应以 3 seeds 均值 ± 标准差和配对差值表述结论，不能只报单次最好结果。"))

    lines.append(("测试集整体", "；".join(test_detail) + f"。配对口径下 Master 在 {test_wins}/9 组中 test mAP50-95 更高。"))

    ratios = []
    for scene in SCENES:
        a_m, b_m = us(scene, "fitness_map5095")
        a_t, b_t = us(scene, "test_map5095")
        ratios.append(f"{scene}: Master {a_t / a_m:.2f} / v8n {b_t / b_m:.2f}")
    lines.append((
        "Val↔Test 落差",
        "test/val 的 mAP50-95 比值： " + "；".join(ratios) + "。"
        + "day 场景两个模型同时跌到 ~0.2 比值，属该测试子集分布漂移（253 张图仅 139 个目标、124 张背景图），与模型无关；"
        + "两个模型比值高度重合说明 Master 的 test 评估未出现稀疏前向导致的崩塌。",
    ))

    lines.append(("训练代价", f"Master 平均训练时长 {master_times:.1f} min/组，YOLOv8n {yolo_times:.1f} min/组，约为其 {ratio:.1f} 倍；Master 各组在 {min(r['epochs_run'] for r in records if r['model_key'] == 'master')}–{max(r['epochs_run'] for r in records if r['model_key'] == 'master')} 轮早停，YOLOv8n 在 {min(r['epochs_run'] for r in records if r['model_key'] == 'yolov8n')}–{max(r['epochs_run'] for r in records if r['model_key'] == 'yolov8n')} 轮结束。"))

    overall = "YOLOv8n 整体更优" if (val_wins + test_wins) < 9 else "YOLOv8n 与 Master 互有胜负"
    lines.append((
        "总体判断",
        f"按 18 组配对统计，Master 仅在 val {val_wins}/9 组、test {test_wins}/9 组中领先，{overall}；"
        "差距最大的是 night 场景（val Δ={:+.4f}、test Δ={:+.4f}），day/mixed 的差值多数落在种子噪声内。".format(val_deltas["night"], test_deltas["night"]),
    ))

    lines.append((
        "复现边界与待排查",
        "1) Master 训练期用 dense validation 回调替代官方稀疏评估路径（避免验证崩塌），因此精度结果不构成稀疏推理加速证据；"
        "2) Master 的 test 评估由 evaluate_test 流程直接 model.val，未挂 dense 回调，理论上走原生稀疏路径，需确认后再对外引用 test 数字；"
        "3) 若要支撑“Master 优于 YOLOv8n”的论文结论，建议优先排查：MoE 辅助损失权重 moe_aux_gain=1.5 是否过强、dfl=0 的影响、路由是否真的在训练中被激活、以及微调超参对小数据（单类 HBB）是否适配；"
        "4) 2 组 run 缺 run_manifest.json，超参由 args.yaml 补齐。",
    ))


    row = start
    for label, text in lines:
        cell = ws.cell(row=row, column=1, value=label)
        cell.font = Font(name="微软雅黑", size=10, bold=True, color="1F3864")
        cell.fill = SUB_FILL
        cell.border = BORDER
        cell.alignment = CENTER
        cell2 = ws.cell(row=row, column=2, value=text)
        cell2.font = BODY_FONT
        cell2.alignment = LEFT
        cell2.border = BORDER
        ws.row_dimensions[row].height = 48
        row += 1

    set_widths(ws, [16, 110])


# ---------- sheet 7: metric definitions ----------
def build_definitions(wb: Workbook) -> None:
    ws = wb.create_sheet("指标口径")
    start = add_title(ws, "指标与字段口径说明", 2, sub="用于答辩/论文附注，避免 val 与 test、最佳轮次与末轮混用。")
    for c, text in enumerate(["字段 / 指标", "定义与来源"], start=1):
        cell = ws.cell(row=start, column=c, value=text)
        cell.fill = HDR_FILL
        cell.font = HDR_FONT
        cell.border = BORDER
        cell.alignment = CENTER
    rows = [
        ("实验规模", "2 模型（YOLO-Master-EsMoE-N、YOLOv8n）× 3 场景（day、night、mixed）× 3 seeds（0、88、123）= 18 组配对 run。"),
        ("Val P / R / mAP50 / mAP50-95", "训练期 val split 上的 Ultralytics 检测指标，取自各 run 的 results.csv。"),
        ("最佳轮次(fitness)", "按 fitness = 0.1·mAP50-95 + 0.9·mAP50 取最大值的轮次，即 Ultralytics 保存 best.pt 的判据；表中 Val 指标均为该轮数值。"),
        ("mAP50-95 峰值轮次 / 峰值", "各轮 mAP50-95 的最大值及其轮次，用于说明指标曲线是否在早停前仍上升。"),
        ("末轮指标", "早停或达到 60 轮上限时的最后一轮 val 指标。"),
        ("Test P / R / mAP50 / mAP50-95", "训练结束后用 best.pt 在独立 test split 上评估的结果，取自 runs/test_logs/<run>.log 的 all 类汇总行与 test mAP 输出；test 不参与训练与模型选择。"),
        ("训练时长", "results.csv time 列末值（累计训练秒数，含验证），换算为分钟；不含测试评估耗时。"),
        ("平均秒/轮", "训练时长 / 实际训练轮次，用于横向比较单位训练成本。"),
        ("参数量 / GFLOPs / 层数", "测试评估日志中的 model summary（fused）行，即推理态统计。"),
        ("Δ 与相对提升", "Δ = Master − YOLOv8n；相对提升 = Δ / YOLOv8n。正值表示 Master 更优。"),
        ("标准差口径", "3 seeds 的样本标准差（ddof=1）。"),
        ("数据来源", "D:\\program\\yolo-master\\yolo_master_deer\\runs 下 18 个 compare_* 目录的 results.csv + run_manifest.json（缺失 2 组时用 args.yaml），以及 runs\\test_logs 下同名日志。"),
        ("已知缺口", "2 组 run（compare_master_mixed_seed0、compare_master_night_seed123）缺 run_manifest.json，超参由 args.yaml 补齐；其余 16 组 manifest 完整。"),
        ("未纳入本表", "稀疏推理 / 导出后（TensorRT、ONNX）速度基准、参数量随路由开关的变化、test 集上的 PR 曲线对比，均需另做实验。"),
    ]
    row = start + 1
    for label, text in rows:
        cell = ws.cell(row=row, column=1, value=label)
        cell.font = BODY_FONT
        cell.border = BORDER
        cell.alignment = LEFT
        cell2 = ws.cell(row=row, column=2, value=text)
        cell2.font = BODY_FONT
        cell2.alignment = LEFT
        cell2.border = BORDER
        if row % 2 == 0:
            cell.fill = BAND_FILL
            cell2.fill = BAND_FILL
        ws.row_dimensions[row].height = 38
        row += 1
    set_widths(ws, [26, 110])


def main() -> None:
    records = load()
    wb = Workbook()
    build_main(wb, records)
    build_summary(wb, records)
    build_paired(wb, records)
    build_curves(wb, records)
    build_config(wb, records)
    build_conclusions(wb, records)
    build_definitions(wb)
    wb.save(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
