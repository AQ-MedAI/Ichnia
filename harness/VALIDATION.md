# 离线验证记录

本仓库由实际评测的 `incremental_state_self_verify` 快照整理，三种变体共用核心，行为由各自 `suite.json` 与 `template.yaml` 指定。

## 2026-11-30 修复验证

使用 Python 3.12.15 执行：

```bash
python3 -m pytest tests -q
python3 variants/incremental_state_self_verify/validate_reflection.py
python3 variants/incremental_state_self_verify/validate_forced_selection.py
```

执行结果：`tests/` **45 项通过**；完整反思运行时 **41 项通过**；独立强制选择 **26 项通过**。

`tests/` 覆盖三种变体的配置隔离、固定节点任务分配、启动端口和路径、节点本地 release 凭据、数据与核心指纹、共享盘写入、打包安装、归档读取及判分恢复。判分测试使用构造的真实 pack 和离线模型替身，不调用外部服务。

反思运行时检查覆盖三次验证上限、答案提交、最终候选强制选择和检查点恢复；强制选择检查属于完整反思检查的子集，不能相加视为不同测试。

数据文件保留原输入按原顺序的前 100 条 JSON 记录，三种 suite 的题数及 SHA-256 同步更新。`RUNTIME.json` 记录 33 个核心执行文件，含研究状态、增量状态以及指纹算法本身。它不代表整个仓库的内容哈希。

## 2026-12-02 增量更新验证

补充远程 API 评测入口、完成凭据字段脱敏，并修复 `document_find` 补充 `url` 字段及研究状态回执格式中性化后，重新计算 `RUNTIME.json` 并复测：

- `tests/` **52 项通过**（新增 API 代理、凭据校验与首题门禁测试）
- `validate_reflection.py` **41 项通过**
- `validate_forced_selection.py` **26 项通过**

## 验证边界

已验证离线逻辑、安装包内容及启动配置。未启动 GPU 模型、未实际挂载 chroot，也未调用真实搜索、阅读、摘要或判分 API；实际部署仍需要匹配的模型、vLLM、端点、凭据及主机权限。`ICHNIA_WORK_DIR` 和判分 `--cache` 必须位于节点本地磁盘，持久结果写入 `ICHNIA_ROOT`。
