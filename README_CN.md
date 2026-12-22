<p align="left">
  <img src="docs/assets/ant-group-afu.png" width="160" alt="Ant Group and Ant Afu">
</p>

<div align="center">
  <p>
    <img src="docs/assets/ichnia.svg" width="220" alt="Ichnia">
  </p>

  <h3>从通用到医学的深度研究智能体</h3>

  <p>
    <a href="https://arxiv.org/abs/2612.34550"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2612.34550-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
    <a href="https://huggingface.co/AQ-MedAI/Ichnia"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/Model-AQ--MedAI%2FIchnia-1677FF?style=flat-square&logo=huggingface&logoColor=white"></a>
    <a href="https://huggingface.co/datasets/AQ-MedAI/Ichnia-base-dataset"><img alt="Dataset on Hugging Face" src="https://img.shields.io/badge/Dataset-Ichnia--base--dataset-0EA5E9?style=flat-square&logo=huggingface&logoColor=white"></a>
    <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-334155?style=flat-square&logo=python&logoColor=white">
    <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square"></a>
  </p>

  <p>
    <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
  </p>
</div>

---

**Ichnia** 是基于 `Qwen3.6-35B-A3B` 构建的紧凑型 **35B-A3B** 深度研究智能体家族，涵盖通用深度研究模型 **Ichnia-base** 与医学深度研究模型 **Ichnia-med**。为在长程研究中保留关键证据，Ichnia 通过结构化研究状态记录关键发现、待核查的问题和来源。每次折叠上下文前，运行时都会对照已记录的工具输出校验状态更新。

## 评测结果

在每题 300 轮预算下，我们在 6 项通用深度研究基准与 3 项医学深度研究基准上对 **Ichnia-base** 与 **Ichnia-med** 进行了系统评测，两者均在 `<40B` 紧凑型智能体中保持领先，并在多项任务上超越规模大得多的开源前沿模型：

![Ichnia 在六项通用与三项医学深度研究基准上的评测结果](docs/assets/ichnia-benchmark-results.png)

- **通用深度研究（`Ichnia-base`，35B 总参 / 3B 激活）**：在全部 6 项通用基准中均位列 `<40B` 参评智能体第一或并列第一——BrowseComp **88.1%**、BrowseComp-ZH **84.8%**、HLE 文本子集（含工具）**63.5%**、DeepSearchQA **94.3%**、LiveBrowseComp **57.6%**、WideSearch **84.0%**，并在 HLE、LiveBrowseComp 与 WideSearch 上超过 `397B` 参数参考系统。
- **医学深度研究（`Ichnia-med`，35B 总参 / 3B 激活）**：在全部 3 项医学基准上领跑紧凑型智能体——HLE 生物/医学子集 **52.7%**、MedProbeBench **52.4/100**（事实一致性达 **91.7**，全局评价 **77.2** 位列全部模型第一）、GuideEvo-Bench **20.8/100**，且每项基准均超越三款更大参数开源模型（`320B–2.8T`）中的两款。

> **评测说明**
>
> BrowseComp、BrowseComp-ZH、LiveBrowseComp、HLE 和 HLE Biology/Medicine 采用准确率。DeepSearchQA 采用宏平均 F1，WideSearch 采用 Item F1 Max@4。MedProbeBench 和 GuideEvo-Bench（内部基准）分别评估指南综合撰写与修订能力，评分范围均为 0–100 分。图中加粗数字表示参数量低于 40B 的智能体在各项基准上的最高分。HLE 默认使用纯文本子集，`†` 表示使用完整测试集。
>
> 图中标有 `*` 的分数为复现结果。三项医学基准上的所有参考模型均由我们评测。我们在自行开展的评测中使用 `gpt-5.6-sol` 进行模型判分。

## 开源内容总览

本次开源内容包括 `Ichnia-base` 模型权重、部分训练轨迹和智能体运行时。技术报告介绍了 `Ichnia-med` 及其评测结果，本次未发布该模型的权重。

| 资源模块 | 内容说明 | 获取方式 |
| --- | --- | --- |
| **技术报告** | Ichnia: From General to Medical Deep Research | [arXiv:2612.34550](https://arxiv.org/abs/2612.34550) |
| **Ichnia-base 模型权重** | 基于 `Qwen3.6-35B-A3B` 的 35B-A3B 通用深度研究模型 | [Hugging Face](https://huggingface.co/AQ-MedAI/Ichnia) · [下载说明](ckpt/README_CN.md) |
| **研究轨迹数据集** | `6,309` 条多步工具调用研究轨迹（共 `9,572` 个上下文片段），标准 OpenAI / Qwen JSONL 格式 | [Hugging Face](https://huggingface.co/datasets/AQ-MedAI/Ichnia-base-dataset) · [格式说明](data/README_CN.md) |
| **智能体运行时与评测框架** | 共享运行时、检索与阅读工具、本地 vLLM 与远程 API 评测脚本、自动判分与离线测试 | 本仓库（[`harness/`](harness/)、[`deployment/`](deployment/)） |
| **运行配置** | 三种声明式评测配置：`no_context`、`incremental_state` 与 `incremental_state_self_verify` | [`variants/`](variants/) · [配置对比](docs/VARIANTS.md) |

## 核心设计

Ichnia 围绕**“更优检索（Search Better）”**与**“持续跟进（Follow Through）”**两大互补原则构建。

![Ichnia 设计原则：更优检索与持续跟进](docs/assets/ichnia-design-principles.png)

**1. 更优检索（Search Better）—— 多源自适应信息获取**
- **网页检索与原文回溯**：智能体可通过 `search` 在指定的排名范围内并行检索，并根据结果缩小查询范围、改写查询或放宽限制。`visit` 并发抓取页面，根据研究目标生成摘要，并为保存的网页文本分配 `doc_id`。上下文折叠后，智能体仍可通过 `find` 和 `read` 查阅已保存的原文片段，核对具体表述或数据。
- **医学文献检索（`Ichnia-med`）**：在开放网页检索之外接入精选医学文献与临床指南语料库，支持来源合规性与发表时间截止过滤。
- **任务自适应策略**：执行轨迹分析表明，Ichnia 能在深度多跳任务中主动偏重探索搜索，在广度信息汇总任务中将更多调用预算转向深度阅读。

**2. 持续跟进（Follow Through）—— 自动校验的结构化研究状态**
- **主动增量维护**：智能体不依赖简单截断，也不在每轮从零重写笔记，而是通过 `commit_research_state` 提交增量更新，持续维护任务约束、候选答案、支持/冲突证据与待核查事项。
- **确定性自动校验**：在提交合并状态并折叠历史对话前，运行时自动核验格式规范、约束/候选/证据之间的引用一致性，以及每条引文和链接与已记录工具输出的来源对应关系，全程无需额外裁判模型。在两种增量研究状态配置下，当 256K 上下文窗口的估算用量达到 192K token 时，运行时会要求智能体提交状态更新，以便在折叠先前轮次时尽量保留关键发现。

## 快速开始

### 1. 安装环境

要求 **Python 3.12+**，在仓库根目录执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e './harness[deployment,dev]'
# 可选：如需在 Linux 上启动本地多卡 vLLM 服务，额外安装 serving 依赖
# pip install -e './harness[deployment,serving]'
```

### 2. 运行评测

**本地多卡 vLLM 部署评测** — 先下载 `Ichnia-base` 模型权重（[`ckpt/README_CN.md`](ckpt/README_CN.md)），复制 [`deployment/env.example`](deployment/env.example) 为 `deployment/.env` 并填写模型路径（`ICHNIA_WEIGHTS`）、运行目录、服务端点与仓库外凭据文件，然后启动：

```bash
cp deployment/env.example deployment/.env
set -a && source deployment/.env && set +a
export ICHNIA_VARIANT_DIR="$PWD/variants/incremental_state"
python3 deployment/serve_and_roll.py --node-rank 0
```

<a id="documentation"></a>

## 仓库导览

| 目录 | 说明 |
| --- | --- |
| [`harness/`](harness/) | 共享智能体运行时、工具接口、任务编排与评测配方（[运行时说明](harness/README.md)） |
| [`variants/`](variants/) | `no_context`、`incremental_state` 与 `incremental_state_self_verify` 三种配置（[配置对比](docs/VARIANTS.md)、[自我验证说明](variants/incremental_state_self_verify/README_SELFVERIFY.md)） |
| [`deployment/`](deployment/) | 本地多卡 vLLM 部署与判分（[部署指南](deployment/README.md)）及远程 API 评测（[API 指南](deployment/API_EVALUATION.md)） |
| [`ckpt/`](ckpt/) | `Ichnia-base` 模型权重下载指引（[`ckpt/README_CN.md`](ckpt/README_CN.md)） |
| [`data/`](data/) | 开源研究轨迹数据集下载、字段规范与 SFT 展平脚本（[`data/README_CN.md`](data/README_CN.md)） |
| [`tests/`](tests/) | 离线单元测试与回归验证套件（[测试说明](harness/VALIDATION.md)） |

## 许可证与声明

本仓库源码采用 [Apache License 2.0](LICENSE) 许可开源。第三方归属说明请参阅 [NOTICE](NOTICE)，免责声明请参阅 [LEGAL.md](LEGAL.md)。托管于 Hugging Face 的模型权重与数据集遵循各自发布条款。

> **医学研究声明**：`Ichnia-med` 及相关医学基准评测仅用于医学循证信息综合与临床指南分析研究，不构成任何医疗建议或临床诊疗依据。

## 引用

如果 Ichnia 对您的研究有所帮助，欢迎引用我们的技术报告：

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
