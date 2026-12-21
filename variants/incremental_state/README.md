# incremental_state 变体

Derived from the shared `harness/`, which is left untouched. 本变体只提供 `suite.json` 与
`template.yaml`，行为由 `suite.json` 的 `variant: incremental_state` 驱动。

| 维度 | 本变体 |
|---|---|
| 增量研究状态工具 | 启用（`DEEPSEARCH_RESEARCH_STATE=autonomous`、`DEEPSEARCH_STATE_DELTA=1`） |
| `agent.max_turns` | 300 |
| 强制作答阈值 | 不强制 |
| 自检 | 关闭 |

即模型通过 `commit_research_state` / `state_delta` 自主维护增量研究状态。

运行：

```bash
export ICHNIA_VARIANT_DIR="$PWD/variants/incremental_state"
python3 deployment/serve_and_roll.py --node-rank 0
```

三变体对照见 `docs/VARIANTS.md`。
