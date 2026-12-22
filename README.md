<p align="left">
  <img src="docs/assets/ant-group-afu.png" width="160" alt="Ant Group and Ant Afu">
</p>

<div align="center">
  <p>
    <img src="docs/assets/ichnia.svg" width="220" alt="Ichnia">
  </p>

  <h3>From General to Medical Deep&nbsp;Research</h3>

  <p>
    <a href="https://arxiv.org/abs/2612.34550"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2612.34550-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
    <a href="https://huggingface.co/AQ-MedAI/Ichnia"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/Model-AQ--MedAI%2FIchnia-1677FF?style=flat-square&logo=huggingface&logoColor=white"></a>
    <a href="https://huggingface.co/datasets/AQ-MedAI/Ichnia-base-dataset"><img alt="Dataset on Hugging Face" src="https://img.shields.io/badge/Dataset-Ichnia--base--dataset-0EA5E9?style=flat-square&logo=huggingface&logoColor=white"></a>
    <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-334155?style=flat-square&logo=python&logoColor=white">
    <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square"></a>
  </p>

  <p>
    <strong>English</strong> &nbsp;|&nbsp; <a href="README_CN.md">简体中文</a>
  </p>
</div>

---

**Ichnia** is a family of compact **35B-A3B** deep research agents built on `Qwen3.6-35B-A3B` for both general (**Ichnia-base**) and medical (**Ichnia-med**) deep research. To help preserve evidence during long investigations, Ichnia tracks key findings, open questions, and source references in a structured research state. Before folding earlier turns, the runtime checks state updates against recorded tool outputs.

## Benchmark Results

Evaluated under a 300-turn budget per task across six general and three medical deep research benchmarks, **Ichnia-base** and **Ichnia-med** consistently lead compact agents (`<40B`) and remain competitive with much larger frontier models:

![Ichnia performance across six general and three medical deep research benchmarks](docs/assets/ichnia-benchmark-results.png)

- **General Deep Research (`Ichnia-base`, 35B / 3B active):** Ranks 1st or joint 1st among `<40B` agents on all six benchmarks—scoring **88.1%** on BrowseComp, **84.8%** on BrowseComp-ZH, **63.5%** on text-only Humanity's Last Exam (HLE) with tools, **94.3%** on DeepSearchQA, **57.6%** on LiveBrowseComp, and **84.0%** on WideSearch—while surpassing larger `397B` references on HLE, LiveBrowseComp, and WideSearch.
- **Medical Deep Research (`Ichnia-med`, 35B / 3B active):** Leads compact agents on all three medical benchmarks—**52.7%** on HLE Biology/Medicine, **52.4/100** on MedProbeBench (with **91.7** factual consistency and the highest overall global evaluation score at **77.2**), and **20.8/100** on GuideEvo-Bench—outperforming two of three larger open-weight models (`320B–2.8T`) on each task.

> **Evaluation note**
>
> BrowseComp, BrowseComp-ZH, LiveBrowseComp, HLE, and HLE Biology/Medicine report accuracy. DeepSearchQA reports macro F1, and WideSearch reports Item F1 Max@4. MedProbeBench and GuideEvo-Bench (internal) score guideline synthesis and revision, respectively, on a 0–100 scale. Bold numbers mark the best scores among agents with fewer than 40B parameters. HLE uses the text-only subset unless marked `†` (full set).
>
> Scores marked `*` are reproduced results. Our team evaluated all reference models on the three medical benchmarks. We used `gpt-5.6-sol` for model-based grading in our own evaluations.

## Release Overview

This release includes the `Ichnia-base` weights, a subset of our training trajectories, and the agent runtime. The technical report describes `Ichnia-med` and its evaluation results. This release does not include `Ichnia-med` weights.

| Resource | Description | Link |
| --- | --- | --- |
| **Technical Report** | Ichnia: From General to Medical Deep Research | [arXiv:2612.34550](https://arxiv.org/abs/2612.34550) |
| **Ichnia-base Weights** | Compact 35B-A3B deep research model (`Qwen3.6-35B-A3B` backbone) | [Hugging Face](https://huggingface.co/AQ-MedAI/Ichnia) · [Download Guide](ckpt/README.md) |
| **Trajectory Dataset** | `6,309` multi-step tool-use trajectories (`9,572` context segments) in OpenAI / Qwen JSONL format | [Hugging Face](https://huggingface.co/datasets/AQ-MedAI/Ichnia-base-dataset) · [Schema](data/README.md) |
| **Agent Runtime & Evaluation** | Shared runtime, retrieval/reading tools, local vLLM & remote API evaluation, automated judging, and offline tests | This repository ([`harness/`](harness/), [`deployment/`](deployment/)) |
| **Agent Configurations** | Three declarative evaluation profiles: `no_context`, `incremental_state`, and `incremental_state_self_verify` | [`variants/`](variants/) · [Comparison](docs/VARIANTS.md) |

## How Ichnia Works

Ichnia is organized around two complementary design principles—**Search Better** and **Follow Through**.

![Ichnia design principles: Search Better and Follow Through](docs/assets/ichnia-design-principles.png)

**1. Search Better — Adaptive Multi-Source Retrieval**
- **Web retrieval & persistent source access:** The agent can run parallel `search` queries over configurable rank windows and narrow, rephrase, or broaden queries based on the results. `visit` fetches pages concurrently, generates focused summaries, and stores the retrieved text under a `doc_id`. After context folding, the agent can still use `find` and `read` to check exact wording or figures in the stored passages.
- **Medical literature access (`Ichnia-med`):** Augments open-web search with a curated medical literature and clinical guideline retriever supporting source-eligibility and publication-date cutoff filters.
- **Task-adaptive search behavior:** Across execution traces, Ichnia automatically allocates more steps to exploratory search on depth-oriented multi-hop tasks and shifts toward deeper source inspection on breadth-oriented aggregation tasks.

**2. Follow Through — Verified Structured Research State**
- **Proactive incremental updates:** Instead of discarding earlier turns or rewriting notes from scratch, the agent submits incremental patches via `commit_research_state` to track requirements, candidate answers, supporting and conflicting evidence, and pending checks.
- **Deterministic runtime verification:** Before committing a merged state and folding prior turns, the runtime checks schema validity, consistency across requirements, candidates, and evidence, and direct traceability of every quotation and URL to recorded tool outputs—requiring no auxiliary judge model. In the two incremental-state configurations, the runtime requires a state update when estimated context usage reaches 192K tokens within the 256K window. This helps preserve key findings as earlier turns are folded.

## Getting Started

### 1. Install

Requires **Python 3.12+**. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e './harness[deployment,dev]'
# Optional: install Linux vLLM serving dependencies for local multi-GPU inference
# pip install -e './harness[deployment,serving]'
```

### 2. Run Evaluation

**Local GPU serving (vLLM):** Download `Ichnia-base` ([`ckpt/README.md`](ckpt/README.md)), copy [`deployment/env.example`](deployment/env.example) to `deployment/.env` with your checkpoint path (`ICHNIA_WEIGHTS`), run directory, endpoints, and external token files, then launch:

```bash
cp deployment/env.example deployment/.env
set -a && source deployment/.env && set +a
export ICHNIA_VARIANT_DIR="$PWD/variants/incremental_state"
python3 deployment/serve_and_roll.py --node-rank 0
```

<a id="documentation"></a>

## Repository Guide

| Path | Contents |
| --- | --- |
| [`harness/`](harness/) | Shared agent runtime, tool interfaces, task orchestration, and recipes ([overview](harness/README.md)) |
| [`variants/`](variants/) | Configs for `no_context`, `incremental_state`, and `incremental_state_self_verify` ([details](docs/VARIANTS.md), [self-verification](variants/incremental_state_self_verify/README_SELFVERIFY.md)) |
| [`deployment/`](deployment/) | Local multi-GPU vLLM serving & judging ([guide](deployment/README.md)) and remote API evaluation ([guide](deployment/API_EVALUATION.md)) |
| [`ckpt/`](ckpt/) | `Ichnia-base` checkpoint download instructions ([`ckpt/README.md`](ckpt/README.md)) |
| [`data/`](data/) | Open-source trajectory dataset download, schema, and SFT loading script ([`data/README.md`](data/README.md)) |
| [`tests/`](tests/) | Offline unit and regression test suite ([validation notes](harness/VALIDATION.md)) |

## License & Notice

This repository is released under the [Apache License 2.0](LICENSE). Please retain [NOTICE](NOTICE) for third-party attributions and review [LEGAL.md](LEGAL.md) for project disclaimers. Model weights and datasets hosted on Hugging Face are governed by their respective release terms.

> **Medical research notice:** `Ichnia-med` and the medical evaluation benchmarks are intended strictly for research on medical evidence synthesis and clinical guideline analysis, and do not constitute medical advice or clinical decision support.

## Citation

If Ichnia contributes to your work, please cite our technical report:

```bibtex
@misc{ichnia2026,
  title       = {Ichnia: From General to Medical Deep Research},
  author      = {{The Ichnia Project Team}},
  year        = {2026},
  eprint      = {2612.34550},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url         = {https://arxiv.org/abs/2612.34550}
}
```
