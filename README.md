# SFIR-Net 🧭

**Context-Aware Visual–Semantic Representation Learning for Reliable Multidimensional Language-Identity Quantification**

> Research code reconstructed from the supplied SFIR-Net manuscript. The implementation follows the manuscript's four-dimensional semantic attribution, context-aware facial calibration, reliability-aware fusion, and joint multi-task objective.

## ✨ Highlights

- **Dimension-aware semantic attribution** for instrumental, affective, cultural, and community identification.
- **Soft multi-dimension evidence assignment** with segment-level reliability instead of hard one-label routing.
- **Question- and semantics-conditioned temporal facial selection** rather than uniform video pooling.
- **Continuous facial-evidence calibration** using semantic–facial discrepancy, visual reliability, and language background.
- **Reliability-aware dimension fusion** for an interpretable student-level representation.
- **Three prediction heads** for the overall score, four-dimensional profile, and high-identification probability.
- **K-fold evaluation entry point** with student-level splitting.

## 🧠 Method-to-Code Correspondence

| Manuscript component | Equations | Implementation |
|---|---:|---|
| Dimension anchors | (1) | `model.py`: `w_q`, `w_g`, `anchors` |
| Semantic soft assignment | (2) | `assignment` |
| Segment reliability / evidence weights | (3) | `segment_reliability`, `omega` |
| Dimension-level semantic evidence | (4) | `affective_encoder`, `semantic_evidence` |
| Semantic stability | (5) | `polarity_heads`, `loss_stab` |
| Context-aware temporal selection | (6) | `w_gv`, `w_sv`, `alpha` |
| Facial evidence aggregation | (7) | `facial_raw` |
| Common-space alignment | (8) | `p_s`, `p_f`, `p_m` |
| Cross-modal discrepancy / reliability | (9) | `discrepancy`, `visual_reliability` |
| Continuous calibration | (10) | `retention`, `facial_calibrated` |
| Reliability-aware dimension weights | (11) | `semantic_reliability`, `rho` |
| Student-level representation | (12) | `dimension_mappings`, `student_representation` |
| Three prediction heads | (13) | `overall_head`, `dimension_heads`, `high_identification_head` |
| Joint objectives | (14)-(18) | `losses.py` |

## 📁 Repository Layout

```text
SFIR-Net-release/
├── config.py          # Manuscript-aligned hyperparameters
├── data.py            # Student-level feature dataset and variable-length collation
├── backbones.py       # Optional RoBERTa, ResNet-18 + temporal Transformer, scale encoder
├── model.py           # SFIR-Net equations (1)-(13)
├── losses.py          # Objectives (5), (14)-(18)
├── train.py           # Training, evaluation, metrics, reproducibility utilities
├── cross_validate.py  # Stratified K-fold evaluation and synthetic smoke data
└── README.md
```

## 🔧 Environment

The manuscript reports the following primary environment:

- Python 3.10
- PyTorch 2.2.1
- CUDA 12.1
- Transformers 4.41
- OpenCV 4.9
- NVIDIA GeForce RTX 4090 24 GB

Recommended installation:

```bash
pip install torch==2.2.1 torchvision transformers==4.41.* scikit-learn scipy numpy opencv-python
```

## 📦 Expected Feature Format

The core model operates on the representations defined by the manuscript. Each student sample is a Python dictionary:

```python
sample = {
    "sample_id": "S0001",
    "q": torch.Tensor[J, Dq],          # scale encodings q_j
    "g": torch.Tensor[J, Dg],          # question-context encodings g_j
    "e": torch.Tensor[I, De],          # text-segment vectors e_i
    "h": torch.Tensor[T, Dh],          # facial temporal vectors h_t
    "m": torch.Tensor[Dm],             # language-background representation M
    "overall_target": float,           # normalized overall score in [0, 1]
    "dimension_target": torch.Tensor[J],
    "class_target": float,             # 1 when overall score >= 0.70
}
```

Save a list of such samples with `torch.save(samples, "dataset.pt")`.

### Front-end encoders

`backbones.py` provides optional building blocks consistent with the manuscript:

- `ScaleEncoder` for normalized scale values.
- `ChineseRobertaEncoder` for Chinese RoBERTa-wwm-ext representations. Instantiate it with `output_dim=cfg.text_dim` for response segments and `output_dim=cfg.question_dim` for question context.
- `ResNet18TemporalEncoder` for frame-level ResNet-18 features followed by a **two-layer temporal Transformer**.
- `BackgroundEncoder` for numeric language-background metadata.

For exact reproduction, follow the manuscript preprocessing protocol before constructing the feature file: transcript correction, face detection/alignment, frame filtering, and student-level modality synchronization.

## 🚀 Training and Cross-Validation

### 1. Implementation smoke test with synthetic features

```bash
python cross_validate.py --folds 3 --epochs 2 --output synthetic_cv.json
```

This mode exists **only to verify the code path, masking, gradients, and metrics**. Its scores are not scientific results and must not be compared with the manuscript tables.

### 2. Cross-validation on a real feature dataset

```bash
python cross_validate.py \
  --data /path/to/MM-MCLI-Structure.pt \
  --folds 5 \
  --epochs 80 \
  --output structure_cv.json
```

The manuscript's published experiment uses a student-disjoint **7:1:2 train/validation/test split**. K-fold evaluation is provided here as an additional robustness check requested for this code release; it should not silently replace the published split when reproducing reported table values.

## ⚙️ Manuscript Defaults

| Hyperparameter | Default |
|---|---:|
| Batch size | 16 |
| Epochs | 80 |
| Optimizer | AdamW |
| Initial learning rate | 2e-5 |
| Weight decay | 0.01 |
| Dropout | 0.30 |
| Semantic assignment temperature | 0.08 |
| Consistency loss weight | 0.40 |
| Discrepancy tolerance | 0.35 |
| Dimension-profile loss weight | 1.00 |
| Semantic-stability loss weight | 0.10 |

## 🧪 Reproducibility Notes

1. **No private dataset values are fabricated.** The supplied manuscript describes MM-MCLI-Structure and MM-MCLI-Affect but does not provide the underlying samples in the attached file.
2. **Feature-level execution is intentional.** It permits deterministic testing of the proposed equations without downloading large pretrained checkpoints.
3. **Equation (5) operationalization.** The manuscript states a reliability-weighted deviation around the dimension-level mean polarity. The code uses weighted absolute deviation so the stability term is non-negative while retaining that centering mechanism.
4. **`lambda_cls`.** Equation (18) includes a classification weight, but the experimental paragraph does not report a separate numerical value. The default is therefore `1.0` and is explicitly exposed in `SFIRConfig` rather than hidden.
5. **Overall output.** The manuscript writes the overall head as a linear prediction. The core code preserves that form. If strict `[0,1]` outputs are required at inference, clamp only for reporting; do not silently alter the training equation.

## 🔍 Three-Round Engineering Validation Log

The final archive was checked through **three successive 3-fold engineering-validation rounds**. These runs use synthetic feature tensors only to test implementation behavior; they do **not** reproduce the private MM-MCLI datasets and are not scientific performance claims.

| Round | Main engineering change | Synthetic 3-fold summary | Interpretation |
|---|---|---|---|
| 1 | Direct manuscript defaults, base Eq. (1)-(18) implementation | MAE 0.512, AUC 0.439 | Forward/backward path was valid, but the manuscript fine-tuning LR `2e-5` was too small for a randomly initialized smoke-test core over 2 epochs. |
| 2 | Separated smoke-test LR (`1e-3`), shape/finite checks, best-epoch fold state, dimension MAE | MAE 0.166, AUC 0.629 | Learning behavior improved; class imbalance from the `>=0.70` threshold made Accuracy misleadingly high and Macro-F1 low. |
| 3 | Balanced mock classes while preserving the `>=0.70` rule, short-sequence stress tests, Eq. (2)/(3)/(6)/(11) normalization invariants | AUC 0.907, Macro-F1 0.828, dimension MAE 0.163 | Classification and normalization checks behaved as expected; no NaN/Inf or mask failures were observed. |

**Important:** Round 3 changes the synthetic-data distribution to balance the two classes, so its regression MAE is not directly comparable with Rounds 1-2. The purpose of all three rounds is defect detection and code hardening, not benchmark optimization.

The final release keeps the manuscript's reported defaults in `SFIRConfig`. A different learning rate must be supplied explicitly for synthetic smoke tests through `--learning-rate`; no hidden parameter substitution is performed.

## 📊 Reported Manuscript Results (Reference Only)

The manuscript reports:

- **MM-MCLI-Structure:** MAE 0.046, RMSE 0.068, AUC 94.27%.
- **MM-MCLI-Affect:** MAE 0.051, Pearson 0.858, Macro-F1 85.08%, AUC 92.86%.

These values are citation/reference targets from the manuscript and are **not regenerated by the synthetic smoke test**.

## ⚖️ Intended Use

The model is intended for group-level educational analysis and support. It should not be used as a substitute for professional educational judgment or as an automated high-stakes decision system for individual students.

---

### Citation

If this implementation supports a publication, cite the corresponding SFIR-Net manuscript and clearly distinguish manuscript-reported results from independently reproduced results.
