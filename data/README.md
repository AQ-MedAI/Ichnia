# Long-Horizon Tool-Use Research Trajectories (`train.jsonl`)

**English** · [简体中文](README_CN.md)

This dataset contains **6,309** multi-step tool-use research trajectories (**9,572** context-window segments in total) in standard OpenAI / Qwen function-calling format.

## Download

- **Hugging Face Dataset**: <https://huggingface.co/datasets/AQ-MedAI/Ichnia-base-dataset>

Download the dataset payload into this directory with `huggingface-cli`:

```bash
pip install -U huggingface_hub
huggingface-cli download --repo-type dataset AQ-MedAI/Ichnia-base-dataset --local-dir ./data
```

Or load directly with Hugging Face `datasets`:

```python
from datasets import load_dataset

ds = load_dataset("AQ-MedAI/Ichnia-base-dataset")
```

## File Overview

- `train.jsonl`: 6,309 JSON Lines records (`1` line = `1` complete problem-solving trajectory), available from the Hugging Face dataset repository above.
- `README.md` / `README_CN.md`: Dataset download, schema, and loading guide.

## Record Schema

Each line in `train.jsonl` is a JSON object with four top-level fields:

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

### Multi-Segment Context Compaction (`segments`)

- **Single-segment trajectories (`num_segments == 1`, 4,556 trajectories)**: Completed within a single context window (`boundary_type == "final"`).
- **Multi-segment trajectories (`num_segments > 1`, 1,753 trajectories)**: When long-horizon browsing approaches context limits, the agent summarizes/commits its intermediate findings (`boundary_type == "compaction"`) and continues in a fresh compacted context window until producing the final answer (`boundary_type == "final"`).

## Expanding to Flat SFT Samples (9,572 Windows)

To flatten `train.jsonl` into the 9,572 individual `(messages, tools)` windows expected by standard SFT frameworks (e.g., TRL, LLaMA-Factory, ms-swift):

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
