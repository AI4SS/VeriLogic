# 🧩 VeriLogic: Reinforcement Learning over Verifiable Logical Reasoning Traces

<p align="center">
  <a href="https://arxiv.org/abs/2611.29147"><img src="https://img.shields.io/badge/arXiv-2611.29147-b31b1b?style=flat-square" alt="arXiv:2611.29147"></a>
  <a href="https://github.com/AI4SS"><img src="https://img.shields.io/badge/AI4SS-24292f?style=flat-square&amp;logo=github" alt="AI4SS"></a>
  <a href="https://github.com/modelscope/ms-swift"><img src="https://img.shields.io/badge/Training-ms--swift-2563eb?style=flat-square" alt="Training: ms-swift"></a>
  <a href="verify.py"><img src="https://img.shields.io/badge/Verifier-Lean%204-087f8c?style=flat-square" alt="Verifier: Lean 4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16803c?style=flat-square" alt="License: MIT"></a>
</p>

## 🌟 Overview

A correct answer can hide an invalid proof. **VeriLogic** asks a model to consider three possibilities: the premises imply a claim, imply its negation, or leave it undecided. Lean 4 checks the submitted proofs, and PSAR-GRPO assigns feedback to the path that produced each one.

[![VeriLogic pipeline: grounding a problem in Lean 4, optimizing three reasoning paths with PSAR-GRPO and repairing proofs using verifier feedback](assets/pipeline.png)](assets/pipeline.png)

*[Figure 2](https://arxiv.org/pdf/2611.29147#page=4). Grounding, path-specific optimization and verifier-guided refinement share the same formal premises and query.*

## ✨ Highlights

- **Grounding:** translate the problem into Lean declarations and a query. True and False examples require a Lean-accepted proof matching the annotation. Unknown examples require only a valid formalization.
- **Optimization:** normalize rewards separately for the positive, negative and unknown paths. Each path's tokens receive its local advantage in addition to the response-level advantage.
- **Refinement:** repair a failed proof using Lean diagnostics while keeping the premises and goal fixed. Failure to prove a claim does not by itself imply Unknown.

**Paper results** ([Table 1](https://arxiv.org/pdf/2611.29147#page=7)). Mean accuracy across MultiLogic, ProofWriter, FOLIO, ProverQA, LogiQA and e-SNLI on Lean-formalized inputs. Gains are in percentage points, computed before rounding.

| Backbone | Strongest reported baseline | VeriLogic | Gain |
| :--- | :--- | ---: | ---: |
| Qwen3-8B | LogicReward · 94.70% | **96.53%** | +1.83 |
| Qwen3-4B | LPT · 84.06% | **90.44%** | +6.39 |
| Llama-3.1-8B | LogicReward · 62.39% | **67.39%** | +5.00 |

**Without test-time repair** ([Figure 3](https://arxiv.org/pdf/2611.29147#page=7)), PSAR-GRPO improves Qwen3-8B accuracy from 92.70% to **93.67%** compared with global GRPO on the same formalized inputs.

## 📂 Project Structure

| Entry point | Purpose |
| :--- | :--- |
| [grounding.py](grounding.py) · [audit.py](audit.py) | Formalize problems, check retention and sample records for human review. |
| [teacher_sft.py](teacher_sft.py) · [warmstart.py](warmstart.py) | Generate and verify three-path demonstrations, then fine-tune the student. |
| [task.py](task.py) · [core.py](core.py) · [run_swift.py](run_swift.py) | Score paths and integrate token-level advantages into ms-swift. |
| [refinement.py](refinement.py) · [verify.py](verify.py) | Select a proof direction, run Lean and handle repairs or fallback predictions. |

## 🚀 Usage

### 1️⃣ Set up the environment

Use CUDA and Lean 4.27.0. Set `LEAN_BIN` if Lean is not on your path. Use one visible GPU for generation and SFT, and two for the `paper` RL profile (`paper-single` for one GPU).

```bash
pip install -r requirements.txt
"${LEAN_BIN:-lean}" --version
```

### 2️⃣ Formalize the data

Supply JSONL splits with `dataset`, `context`, `question` and `gold` (`True`, `False` or `Unknown`). Set `WORK` to a new output directory and `FORMALIZER` to a local model. For original LogiQA and MultiLogic labels, add `--normalize` to both commands.

```bash
mkdir -p "$WORK"
python pipeline.py ground --model "$FORMALIZER" --device cuda \
  --input "$RAW_TRAIN" --output "$WORK/train-audit.jsonl" \
  --train-output "$WORK/train.jsonl"
python pipeline.py ground --model "$FORMALIZER" --device cuda \
  --input "$RAW_TEST" --output "$WORK/test.jsonl"
```

### 3️⃣ Generate demonstrations and train

Set `TEACHER` and `BASE` to the teacher and student model directories. The teacher writes all three explanations and verdicts, any required proof and the final label without seeing the reference answer. Set `SFT_STEPS` to the warm-start budget.

```bash
python pipeline.py sft --model "$TEACHER" --device cuda \
  --input "$WORK/train.jsonl" --output "$WORK/sft.jsonl"
export MODEL="$WORK/merged" TRAIN="$WORK/train.jsonl" OUT="$WORK/rl"
python warmstart.py --model "$BASE" --data "$WORK/sft.jsonl" \
  --out "$MODEL" --steps "$SFT_STEPS"
PROFILE=paper bash run_swift.sh
```

### 4️⃣ Run inference

Set `CKPT` to the saved adapter directory under `OUT`. The predictions include the selected action, verification attempts and final decision.

```bash
python pipeline.py infer --model "$MODEL" --adapter "$CKPT" --device cuda \
  --input "$WORK/test.jsonl" --output "$WORK/predictions.jsonl" --repairs 3
```

For the matched comparison, train a second adapter with `PSAR_LOCAL_WEIGHT=0` in a separate output directory. Run both adapters with `--repairs 0` and identical decoding settings.

## 📖 Citation

If you use VeriLogic in your research, please cite the [paper](https://arxiv.org/abs/2611.29147).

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

## 📜 License

[MIT](LICENSE).
