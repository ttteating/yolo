# 验证记录

- IoMin抑制回归、默认配置完整性、Master模型配置：21项通过，见`verification_core.xml`。
- CI P0/P1适配器门：`test_molora_dtype.py`、`test_molora_backend_roundtrip.py`、`test_molora_merge_semantics.py`、`test_adapter_backend_contract.py`，13项通过。
- 原生test：18/18组成功，所有AP与`runs/test_rerun/results.jsonl`末条成功记录相差小于1e-8。
- 缓存重算AP：18组均与本轮原生验证器AP相差小于1e-8；A1六组同样通过。
- 原数据标签与隔离标签：3800个文件的SHA256均与准备阶段manifest一致，未修改。
- 新增Python脚本、IoMin实现及回归测试：Ruff检查和格式检查通过，codespell检查通过。
- 全仓Ruff检查发现2859条存量问题，格式检查71个文件未通过；结果分别见`ruff_repository.txt`、`ruff_format_repository.txt`。未修复无关文件。
- 全仓codespell存在分类词表等存量命中，见`codespell_repository.txt`。没有据此改动数据词表。
- 本次Markdown位于独立实验目录，不属于根MkDocs的`docs/en/`输入范围，未重建整个文档站。

指定Python环境最初未安装pytest/Ruff/codespell，工具已隔离安装至`runs2/tools/`。
pytest启动时须先调用`scripts/common.py`的`load_local_ultralytics()`，避免系统旧editable安装导入其他工程。
首次适配器测试因沙箱阻止临时目录创建而报fixture错误，随后获准在runs2临时目录重新运行，13项全部通过。

C/B训练未启动，原因是FP-bg所需独立含盆无鹿评估图缺失，不属于未通过的模型实验。
