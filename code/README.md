# VeriLogic: Reinforcement Learning over Verifiable Logical Reasoning Traces

<p align="center">
  <a href="https://arxiv.org/abs/2611.29147">
    <img src="https://img.shields.io/badge/arXiv-2611.29147-b31b1b?style=flat-square" alt="arXiv">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License">
  </a>
</p>

![Pipeline Overview](assets/pipeline.png)

This repository contains the official implementation of [**VeriLogic: Reinforcement Learning over Verifiable Logical Reasoning Traces**](https://ai4ss.github.io/VeriLogic/).

> **Abstract** — A correct answer can hide a flawed proof. VeriLogic uses Lean 4 to check intermediate proofs and rewards each reasoning path separately. At inference time, the model uses Lean's feedback to repair failed proofs.

---

## ✨ Highlight

VeriLogic outperforms the strongest baseline for each model in average accuracy across six benchmarks.

- **+1.83** percentage points on **Qwen3-8B**
- **+6.39** percentage points on **Qwen3-4B**
- **+5.00** percentage points on **Llama-3.1-8B**

---

## 🗓️ Timeline

- **[2026-12-17]** We released the training and inference code.
- **[2026-11-22]** We submitted the paper to [arXiv](https://arxiv.org/abs/2611.29147).

---

## 📂 Project Structure

- [`pipeline.py`](pipeline.py) — Data preparation, demonstration generation and inference.
- [`warmstart.py`](warmstart.py) — Supervised fine-tuning.
- [`run_swift.sh`](run_swift.sh) — PSAR-GRPO training with ms-swift.
- [`verify.py`](verify.py) and [`refinement.py`](refinement.py) — Lean 4 proof checking and repair.

---

## 🚀 Usage

### 1️⃣ Preparation

#### Environment Setup

Our RL training configuration requires **2 × NVIDIA H100 GPUs**.

Install CUDA and Lean 4.27.0. Run the commands below from the repository root.

```bash
cd code
pip install -r requirements.txt
```

#### Data Preparation

Prepare training and test JSONL files with `dataset`, `context`, `question` and `gold` (`True`, `False` or `Unknown`). Replace the example paths with your local paths.

```bash
export CUDA_VISIBLE_DEVICES=0
mkdir work

python pipeline.py ground --model models/formalizer --device cuda \
    --input data/train.jsonl --output work/audit.jsonl --train-output work/train.jsonl

python pipeline.py ground --model models/formalizer --device cuda \
    --input data/test.jsonl --output work/test.jsonl
```

For the original LogiQA and MultiLogic labels, add `--normalize` to both commands.

### 2️⃣ Run

#### Supervised Fine-Tuning

```bash
python pipeline.py sft --model models/teacher --device cuda \
    --input work/train.jsonl --output work/sft.jsonl

python warmstart.py --model models/qwen3 --data work/sft.jsonl --out work/merged
```

#### Reinforcement Learning

```bash
CUDA_VISIBLE_DEVICES=0,1 PROFILE=paper MODEL=work/merged \
    TRAIN=work/train.jsonl OUT=work/rl bash run_swift.sh
```

### 3️⃣ Evaluation

#### Inference

Set `CKPT` to the saved adapter directory under `work/rl/`.

```bash
CKPT=work/rl/path/to/checkpoint
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --device cuda \
    --model work/merged --adapter "$CKPT" \
    --input work/test.jsonl --output work/predictions.jsonl
```

---

## 📖 Citation

```bibtex
@misc{chen2026verilogic,
  title         = {{VeriLogic}: Reinforcement Learning over Verifiable Logical Reasoning Traces},
  author        = {ZeLiang Chen and Yunyao Zhang and Xinglang Zhang and Wenbing Li and Junqing Yu and Zikai Song},
  year          = {2026},
  eprint        = {2611.29147},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.29147}
}
```

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).
