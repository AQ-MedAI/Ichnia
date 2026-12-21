# harness/ — Ichnia 评测核心

本目录是三个变体共用的唯一评测核心，包含：

- `agentic/` —— 运行时库：模型客户端（`model_clients/`）、对话/上下文管理（`conversations/`）、
  工具（`tools/`，含 `web_search/`）、编排（`orchestration/`）、数据集与评测（`datasets/`、`evaluation/`）、
  可观测性与 SFT 导出等。
- `recipe/` —— 配方：`web_search/`（agent orchestrator、候选选择、runners、judge、配置）、
  `wide_search/`、`common/`（含 `runtime_identity.py` 指纹）、`dashboard/`（Streamlit 看板）。
- `rollout_runtime/` —— 节点内任务池与 claim worker（`runtime/`）。
- `RUNTIME.json` —— 核心执行文件的指纹与逐文件 sha256（契约，见下）。
- `setup.py` —— 安装入口（`pip install -e .`，Python ≥ 3.12）。

## 安装

```bash
pip install -e .
# 可选附加：.[deployment] / .[serving] / .[dashboard] / .[inference] / .[wide_search] / .[sandbox] / .[dev]
```

## 源码指纹

`recipe/common/runtime_identity.py` 对一组核心执行文件做 sha256，汇总成 `source_fingerprint`，
部署侧据此核对实际运行的是哪一版源码。复算：

```bash
python -c 'from pathlib import Path; from recipe.common.runtime_identity import runtime_identity; print(runtime_identity(Path("."))["source_fingerprint"])'
```

当前指纹记录在 `RUNTIME.json`：

```
source_fingerprint = 22ba708fd36dadda0bc0190fb6bdcd0f267dc48a1ba3ecd2a15fe2b2146cb5c8
```

## 变体如何共用这套核心

三个变体不改 harness 源码，只通过 `variants/<name>/suite.json` + `template.yaml` 开关行为。
`web_search` 的自检（`SelfVerificationConfig`）默认关闭、增量研究状态按变体注入；详见 `docs/VARIANTS.md`。
