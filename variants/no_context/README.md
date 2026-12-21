# no_context 变体

Derived from the shared `harness/`, which is left untouched. 本变体只提供 `suite.json` 与
`template.yaml`，行为由 `suite.json` 的 `variant: no_context` 驱动。

| 维度 | 本变体 |
|---|---|
| 增量研究状态工具 | 关闭（不注入 `commit_research_state` / `state_delta`） |
| `agent.max_turns` | 650 |
| 强制作答阈值 | 192K token（`DEEPSEARCH_ANSWER_AT_TOKENS=196608`） |
| 自检 | 关闭 |

即不使用增量状态压缩；因上下文涨得更快，放宽轮次上限并在 192K token 处强制作答。

运行：

```bash
export ICHNIA_VARIANT_DIR="$PWD/variants/no_context"
python3 deployment/serve_and_roll.py --node-rank 0
```

三变体对照见 `docs/VARIANTS.md`。
