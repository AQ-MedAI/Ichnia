# 模型权重下载说明（`Ichnia-base`）

[English](README.md) · **简体中文**

**Ichnia** 模型权重（基于 `Qwen3.6-35B-A3B`）托管在 Hugging Face，不直接存放在本代码仓库中。

## 下载地址

- **Hugging Face**：<https://huggingface.co/AQ-MedAI/Ichnia>

可使用 `huggingface-cli` 将完整模型权重下载至当前目录：

```bash
pip install -U huggingface_hub
huggingface-cli download AQ-MedAI/Ichnia --local-dir ./ckpt
```

或通过 Git LFS 克隆：

```bash
git lfs install
git clone https://huggingface.co/AQ-MedAI/Ichnia ckpt
```

## 使用方式

下载完成后，在启动本地 vLLM 推理服务前，将 `deployment/.env` 中的 `ICHNIA_WEIGHTS` 指向模型权重的绝对路径。详细部署与评测步骤请参阅 [deployment/README.md](../deployment/README.md) 与 [根目录说明文档](../README_CN.md)。
