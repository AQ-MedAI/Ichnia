# 长程工具调用研究轨迹数据集（`train.jsonl`）

[English](README.md) · **简体中文**

本数据集包含 **6,309** 条多步工具调用深度研究轨迹（共 **9,572** 个上下文窗口片段），采用标准 OpenAI / Qwen 函数调用（function-calling）格式。

## 数据下载

- **Hugging Face 数据集**：<https://huggingface.co/datasets/AQ-MedAI/Ichnia-base-dataset>

可使用 `huggingface-cli` 将数据集下载至当前目录：

```bash
pip install -U huggingface_hub
huggingface-cli download --repo-type dataset AQ-MedAI/Ichnia-base-dataset --local-dir ./data
```

或使用 Hugging Face `datasets` 直接加载：

```python
from datasets import load_dataset

ds = load_dataset("AQ-MedAI/Ichnia-base-dataset")
```

## 文件说明

- `train.jsonl`：共 6,309 条 JSON Lines 记录（每行对应 `1` 条完整求解轨迹），请从上述 Hugging Face 数据集仓库下载。
- `README.md` / `README_CN.md`：数据集下载、字段规范与加载示例。

## 记录格式（Record Schema）

`train.jsonl` 中每一行均为包含四个顶层字段的 JSON 对象：

```json
{
  "trajectory_id": "traj_000001",
  "num_segments": 2,
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "search",
        "description": "...",
        "parameters": { "type": "object", "properties": { ... } }
      }
    }
  ],
  "segments": [
    {
      "segment_index": 0,
      "boundary_type": "compaction",
      "messages": [
        { "role": "system", "content": "..." },
        { "role": "user", "content": "..." },
        {
          "role": "assistant",
          "reasoning_content": "...",
          "content": "",
          "tool_calls": [
            {
              "id": "call_...",
              "type": "function",
              "function": { "name": "search", "arguments": { ... } }
            }
          ]
        },
        { "role": "tool", "tool_call_id": "call_...", "name": "search", "content": "..." }
      ]
    },
    {
      "segment_index": 1,
      "boundary_type": "final",
      "messages": [ ... ]
    }
  ]
}
```

### 多窗口上下文折叠（`segments`）

- **单窗口轨迹（`num_segments == 1`，共 4,556 条）**：在单个上下文窗口内完成求解（`boundary_type == "final"`）。
- **多窗口折叠轨迹（`num_segments > 1`，共 1,753 条）**：在长程检索接近上下文长度限制时，智能体总结并提交阶段性研究状态（`boundary_type == "compaction"`），随后在新的精简上下文窗口中继续研究，直至输出最终答案（`boundary_type == "final"`）。

## 展平为标准 SFT 训练样本（9,572 个窗口）

若需将 `train.jsonl` 展平为常见 SFT 框架（如 TRL、LLaMA-Factory、ms-swift）可直接读取的 9,572 条独立 `(messages, tools)` 样本，可参考以下脚本：

```python
import json

samples = []
with open("train.jsonl", encoding="utf-8") as f:
    for line in f:
        traj = json.loads(line)
        for seg in traj["segments"]:
            samples.append({
                "trajectory_id": traj["trajectory_id"],
                "segment_index": seg["segment_index"],
                "boundary_type": seg["boundary_type"],
                "messages": seg["messages"],
                "tools": traj["tools"],
            })
print(f"Loaded {len(samples)} context-window samples.")
```
