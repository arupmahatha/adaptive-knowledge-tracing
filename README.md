# Adaptive Knowledge Tracing

Knowledge tracing (predicting whether a learner will answer the next question correctly, given
their practice history) on the Kaggle **Riiid! Answer Correctness Prediction** dataset schema.
This repo implements and compares two families of approaches — an attention-based deep model
and gradient-boosted trees — and studies how each can be adapted to a **concept the model has
never seen before**, without a full retrain.

## Overview

| Notebook | Approach | Task |
|---|---|---|
| `akt-adaptive-learning.ipynb` | AKT (Rasch embeddings + exponential-decay attention) | Full pipeline: train/eval on Riiid, AKT-R vs AKT-NR ablation, interpretability |
| `akt-lora-adaptive-learning-model.ipynb` | AKT + LoRA | Adapt a frozen AKT model to an unseen concept using low-rank adapters |
| `xgb-adaptive-learning.ipynb` | XGBoost | Feature-engineered gradient-boosting baseline vs. logistic regression |
| `xgb-new-concept-adaptive-learning.ipynb` | XGBoost | Adapt a frozen XGBoost model to an unseen concept via feature recomputation + residual correction |

## Results

**AKT (attention-based deep model)**
- 0.79 AUC / 0.86 F1 on a 100K-interaction sample, 5-fold learner-level cross-validation
- Rasch embeddings model per-question difficulty (`x_t = c_ct + mu_q * d_ct`); attention weights
  decay exponentially with a learnable rate, using a context-aware time distance computed via a
  secondary softmax over query-key similarities

**AKT + LoRA (concept adaptation)**
- Zero-shot AUC on an unseen concept: **0.53**
- After fine-tuning rank-8 LoRA adapters (only ~5% of parameters trainable, backbone frozen): **0.83 AUC**

**XGBoost (gradient boosting baseline)**
- 0.71 AUC / 0.79 F1 on 1M+ interactions using 15 engineered features (expanding user/concept
  accuracy, rolling windows, recency)
- Outperforms a logistic regression baseline on the same features

**XGBoost concept adaptation**
- Zero-shot AUC on an unseen concept: 0.60
- After 2-stage adaptation (feature recomputation on the frozen model, then a residual-corrector
  model): **0.74 AUC** (F1 0.82 → 0.83)

## Key Ideas

- **No-leakage sequencing**: all rolling/expanding features and attention masks are strictly
  causal — verified empirically that perturbing a future response has zero effect on earlier
  predictions.
- **Learner-level splitting**: train/val/test splits are done at the learner level (not the row
  level) so no learner's history leaks across splits.
- **Concept-holdout adaptation**: both the AKT+LoRA and XGBoost pipelines simulate a realistic
  cold-start scenario — a brand-new concept appears after the base model is trained — and compare
  zero-shot performance against lightweight adaptation strategies.
- **Interpretability**: AKT's attention weights and learned per-question difficulty parameters
  are visualized to sanity-check that the model's learned notion of difficulty matches intuition.

## Repo Structure

```
adaptive-knowledge-tracing/
├── akt-adaptive-learning.ipynb                  # AKT model, full training + evaluation pipeline
├── akt-lora-adaptive-learning-model.ipynb       # LoRA adapters for concept-level adaptation
├── xgb-adaptive-learning.ipynb                  # XGBoost baseline vs. logistic regression
├── xgb-new-concept-adaptive-learning.ipynb      # XGBoost concept-holdout adaptation
└── README.md
```

## Dataset

[Kaggle Riiid! Answer Correctness Prediction](https://www.kaggle.com/c/riiid-test-answer-prediction) —
student interaction logs (`user_id`, `question_id`, `part`/concept, `answered_correctly`, timing
features). Notebooks run on a 0.1%–1% sample by default for fast iteration; the pipeline scales to
the full ~101M-row dataset by adjusting the sample-fraction config.

## Tech Stack

Python, PyTorch, XGBoost, scikit-learn, Pandas, NumPy

## Reference

Ghosh, A., Heffernan, N., & Lan, A. S. (2020). *Context-Aware Attentive Knowledge Tracing.*
Proceedings of the 26th ACM SIGKDD Conference on Knowledge Discovery & Data Mining (KDD '20).
https://doi.org/10.1145/3394486.3403282

## How to Run

Each notebook is self-contained — set `BASE_DIR` in the setup cell and run top to bottom.
Tested on Kaggle/Colab; no external file imports required.

```bash
pip install torch xgboost scikit-learn pandas numpy
```
