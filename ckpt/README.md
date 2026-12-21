# Model Checkpoint (`Ichnia-base`)

**English** · [简体中文](README_CN.md)

Model weights for **Ichnia** (`Qwen3.6-35B-A3B` backbone) are hosted on Hugging Face rather than stored in this Git repository.

## Download

- **Hugging Face**: <https://huggingface.co/AQ-MedAI/Ichnia>

You can download the checkpoint into this directory using `huggingface-cli`:

```bash
pip install -U huggingface_hub
huggingface-cli download AQ-MedAI/Ichnia --local-dir ./ckpt
```

Or clone via Git LFS:

```bash
git lfs install
git clone https://huggingface.co/AQ-MedAI/Ichnia ckpt
```

## Usage

After downloading, set `ICHNIA_WEIGHTS` in `deployment/.env` to the absolute path of the downloaded checkpoint directory before launching local vLLM serving. See [deployment/README.md](../deployment/README.md) and the [root README](../README.md) for deployment and evaluation instructions.
