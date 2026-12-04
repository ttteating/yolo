# 本地实验面板

在 phase6 目录运行 `python dashboard/app.py`，浏览器打开 http://127.0.0.1:8765 。仅监听本机，不需要训练环境。CSV 功能只使用 Python 标准库；Excel 导入需要 `pip install -r dashboard/requirements.txt`。

默认统一数据为 `data/experiments.csv`，来自 `reports/current_audit/all_runs.csv` 的 59 条审计记录，其中 53 条纳入默认统计。运行 `python dashboard/prepare_data.py` 可从该审计表重新生成。不会重新扫描原始训练目录，审计表更新后需重新生成。原始汇总 CSV、Excel 不重复拼接。尚未生成摘要的训练不包含在此表中。

支持 CSV（UTF-8 或 GB18030）和 XLSX 导入。Excel 合并所有非空工作表，各表需使用同一表头。导入保存在当前浏览器页面内存，不写回默认文件。上传限制 15 MB。原文件路径仅为追溯文字，不会读取路径中的模型或图片。

必需列：实验模型、场景、precision、recall、map50、map50-95。指标必须为 0–1 数字。配置分组 group 应由可信的数据整理过程生成，需覆盖数据、模型、权重、训练配方和预算等差异。缺少 group 时逐行分组；缺少 selected 时默认不统计，可勾选查看全部。selected 为 True 的记录默认纳入统计。

最佳/最差对应整次实验；各指标来自按 mAP50-95 选择的最佳轮次。均值按配置分组计算，标准差使用样本标准差；单种子不计算标准差。若查看全部导致同组种子重复或缺失，则不计算该组均值/标准差。不同硬件的速度不平均。

导出明细包含原始指标与追溯字段；导出统计包含指标、筛选条件和是否包含未选记录。当前不包含曲线、训练、推理、显著性检验和独立测试集评估。比较表的配置编号保留供核查，不把跨配置的最高分称为公平的模型性能结论。

测试：`python -m unittest discover -s dashboard -p "test_*.py"`。
