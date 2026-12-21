# 三个评测变体的行为差异

三个变体共用同一套 `harness/` 源码，差异完全由各自 `variants/<name>/suite.json` 的 `variant` 字段
（以及 `self_verification` 块）驱动，由 `deployment/protocol.py` 的 `config()` / `environment()` 翻译成
运行配置与环境变量。下表为 `effort=100` 下的实测结果（见仓库自检脚本）：

| 维度 | no_context | incremental_state | incremental_state_self_verify |
|---|---|---|---|
| `agent.max_turns` | 650 | 300 | 300 |
| 强制作答阈值 `DEEPSEARCH_ANSWER_AT_TOKENS` | 196608 | 0（不强制） | 0（不强制） |
| 增量研究状态 `DEEPSEARCH_RESEARCH_STATE` | —（不注入） | autonomous | autonomous |
| 状态增量 `DEEPSEARCH_STATE_DELTA` | — | 1 | 1 |
| 自检 `agent.self_verification.enabled` | 否 | 否 | 是 |

## 各变体说明

- **no_context**：不启用增量研究状态工具（不注入 `commit_research_state` / `state_delta`）。因为上下文会更快
  涨满，所以把每题轮次上限放宽到 650，并在 192K token 处强制作答。

- **incremental_state**：启用增量研究状态（`commit_research_state` / `state_delta`），模型自主维护研究状态；
  轮次上限 300，不设强制作答阈值。

- **incremental_state_self_verify**：在 `incremental_state` 基础上，额外启用**有界自检 + 强制最终选择**
  （`self_verification`）。首答后最多 3 次独立自检与携带反馈的重答，三次仍不通过则由一次无工具的选择器
  在候选中强制选出最终答案。详见 `variants/incremental_state_self_verify/README_SELFVERIFY.md`；
  实现位于共享 `harness/recipe/web_search/agent/{orchestrator,candidate_selection}.py`。

## 设计说明

`harness/recipe/web_search/config.py` 的 `SelfVerificationConfig.enabled` 等字段为普通可配项（默认关闭），
由 `suite.json` 的 `self_verification` 块打开。自检版的 orchestrator 是向后兼容超集：当 `enabled=false` 时
自检分支根本不进入，因此同一套核心可同时服务三个变体，无需为变体分叉源码。

## 数据集

三个变体统一使用原 BrowseComp 输入的前 100 条记录，保留原顺序。三份 suite 的题数与数据哈希一致。自我反思版的早期实验使用过 289 题 BrowseComp-zh 数据，当前发布样本为 BrowseComp 前 100 题。
