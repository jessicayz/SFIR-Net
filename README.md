<div align="center">

# SFIR-Net

### Context-Aware Visual–Semantic Representation Learning for Reliable Multidimensional Language-Identity Quantification from Interview Videos

**Official PyTorch Implementation**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.1-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white)
![Task](https://img.shields.io/badge/Task-Multimodal%20Learning-6A5ACD)
![License](https://img.shields.io/badge/License-MIT-green)

**Semantic Attribution · Facial Evidence Calibration · Reliability-Aware Fusion · Multitask Prediction**

</div>

---

## 1. Description

**SFIR-Net (Semantic-Facial Identity Representation Network)** is a context-aware multimodal learning framework for student-level language-identity quantification from interview videos. It jointly models structured scale responses, open-ended semantic evidence, facial-expression dynamics, question context, and language-background information while preserving the multidimensional structure of language identity.

SFIR-Net organizes evidence along four identity dimensions:

- **Instrumental identification**
- **Affective identification**
- **Cultural identification**
- **Community identification**

The framework contains three principal components:

1. **Dimension-Aware Semantic Evidence Attribution** assigns open-ended response segments to one or more identity dimensions according to semantic relevance and segment reliability.
2. **Context-Aware Facial Evidence Calibration** identifies informative facial intervals and continuously regulates visual evidence according to question context, semantic consistency, visual reliability, and language background.
3. **Reliability-Aware Fusion** integrates scale anchors, semantic evidence, calibrated facial evidence, and language-background information into a student-level representation.

The network jointly predicts:

- a normalized **overall identification score**;
- a **four-dimensional identification profile**; and
- the **probability of high identification**.

SFIR-Net is designed for educational research and group-level analytical applications. It is not intended to replace professional educational judgment or to support automated high-stakes decisions concerning individual students.

---

## 2. Dataset Information

The SFIR-Net study uses two student-level multimodal datasets: **MM-MCLI-Structure** and **MM-MCLI-Affect**.

### 2.1 MM-MCLI-Structure

| Item | Information |
|---|---|
| Number of students | **1,268** |
| Primary purpose | Evaluation of identification structure and overall-score stability |
| Modalities | Scale responses, open-ended text, interview transcripts, facial-expression sequences, language-background metadata |
| Cronbach's alpha | **0.91** |
| KMO | **0.89** |
| CR | **0.88** |
| AVE | **0.62** |
| Mean overall score | **0.73** |
| High-identification proportion | **68.42%** |

### 2.2 MM-MCLI-Affect

| Item | Information |
|---|---|
| Number of students | **642** |
| Primary purpose | Evaluation of affect-rich responses and semantic-facial consistency |
| Additional emphasis | Affective experience and expressive pressure |
| Cronbach's alpha | **0.89** |
| KMO | **0.86** |
| CR | **0.86** |
| AVE | **0.59** |
| Mean overall score | **0.71** |
| High-identification proportion | **64.95%** |

### 2.3 Data Acquisition

The experimental protocol uses the following acquisition settings:

- Interview video: **Sony FDR-AX60**, 1920 × 1080 pixels, 25 frames/s.
- Audio: **RODE Wireless GO II**, 48 kHz, 24 bit.
- Audio-video synchronization: **OBS Studio 30.1**.
- Speech transcription: **Whisper large-v3**, followed by researcher correction.
- Video decoding: **FFmpeg 6.1**.
- Candidate-frame extraction: **5 frames/s**.
- Face detection and alignment: **RetinaFace-ResNet50** with five-point facial alignment.
- Facial crop resolution: **224 × 224** pixels.
- Annotation platform: **Label Studio 1.13.1**.

Frames affected by severe blur, substantial occlusion, or invalid face detection are excluded from subsequent modeling. Two annotators independently label semantic evidence and facial evidence, and disagreements are adjudicated by a third researcher. Categorical agreement is assessed using Cohen's kappa, while continuous ratings are assessed using the intraclass correlation coefficient.

### 2.4 Labels and Data Partition

Questionnaire responses are screened for completeness, anomalous responses, and logical consistency. Reverse-coded items are transformed before calculating the four dimensional scores and the overall score. All scores are normalized to **[0, 1]**. Samples with an overall score of at least **0.70** are labeled as high identification.

The two datasets use a **student-disjoint 7:1:2 training/validation/test partition**. All modalities belonging to the same student remain in the same subset to prevent information leakage across subsets.

### 2.5 Data Access and Privacy

Participant-level MM-MCLI data are not distributed through this repository. Access to interview videos, transcripts, facial images, annotations, and language-background metadata must comply with informed-consent provisions, institutional review requirements, and applicable data-governance policies.

Public repositories must not contain personally identifiable participant data or materials that permit participant re-identification.

---

## 3. Code Information

### 3.1 Repository Structure

```text
SFIR-Net/
├── config.py          # Model dimensions, loss coefficients, and training settings
├── data.py            # Feature dataset, validation rules, and variable-length collation
├── backbones.py       # Text, visual, scale, and background encoders
├── model.py           # SFIR-Net architecture corresponding to Eqs. (1)-(13)
├── losses.py          # Semantic-stability and joint objectives corresponding to Eqs. (5), (14)-(18)
├── train.py           # Training, evaluation, metric computation, and reproducibility utilities
├── cross_validate.py  # Stratified K-fold evaluation
└── README.md
```

### 3.2 Method-to-Code Correspondence

| SFIR-Net component | Equation(s) | Implementation |
|---|---:|---|
| Four-dimensional identity anchors | (1) | `model.py`: `w_q`, `w_g`, `anchors` |
| Semantic soft assignment | (2) | `assignment` |
| Segment reliability and evidence weighting | (3) | `segment_reliability`, `omega` |
| Dimension-level semantic evidence | (4) | `affective_encoder`, `semantic_evidence` |
| Semantic stability constraint | (5) | `polarities`, `mean_polarity`, `loss_stab` |
| Context-aware temporal selection | (6) | `w_gv`, `w_sv`, `alpha` |
| Raw facial evidence | (7) | `facial_raw` |
| Common-space alignment | (8) | `p_s`, `p_f`, `p_m` |
| Semantic-facial discrepancy and visual reliability | (9) | `discrepancy`, `visual_reliability` |
| Continuous facial calibration | (10) | `retention`, `facial_calibrated` |
| Reliability-aware dimension weighting | (11) | `semantic_reliability`, `rho` |
| Student-level identity representation | (12) | `dimension_mappings`, `student_representation` |
| Prediction heads | (13) | `overall_head`, `dimension_heads`, `high_identification_head` |
| Joint learning objectives | (14)-(18) | `losses.py` |

### 3.3 Evaluation Metrics

The implementation supports the metrics used for continuous-score estimation and high-identification recognition:

- Mean Absolute Error (**MAE**)
- Root Mean Squared Error (**RMSE**)
- Pearson correlation coefficient
- Spearman correlation coefficient
- Accuracy
- Macro-F1
- Area Under the ROC Curve (**AUC**)
- Four-dimensional profile MAE

### 3.4 Input Representation

The core SFIR-Net model operates on student-level multimodal representations:

- scale encodings `q`;
- question-context encodings `g`;
- text-segment semantic representations `e`;
- temporal facial representations `h`;
- language-background representations `m`.

Variable-length text and facial sequences are supported through explicit validity masks. Dataset validation checks sample identifiers, tensor dimensions, target ranges, sequence lengths, and numerical validity before training.

---

## 4. Usage Instructions

### 4.1 Clone the Repository

```bash
git clone https://github.com/<username>/SFIR-Net.git
cd SFIR-Net
```

### 4.2 Create the Python Environment

```bash
conda create -n sfirnet python=3.10 -y
conda activate sfirnet
```

Install the required packages:

```bash
pip install torch==2.2.1 torchvision==0.17.1 \
    transformers==4.41.* numpy scipy scikit-learn opencv-python
```

### 4.3 Prepare the Feature Dataset

The core implementation accepts a `.pt` file containing student-level samples. Each sample follows the structure below:

```python
sample = {
    "sample_id": "S0001",

    # Four dimensions: instrumental, affective, cultural, and community
    "q": q_tensor,                 # Shape: [4, 32]
    "g": g_tensor,                 # Shape: [4, 64]

    # Variable-length multimodal sequences
    "e": text_tensor,              # Shape: [I, 128]
    "h": facial_tensor,            # Shape: [T, 128]

    # Language-background representation
    "m": background_tensor,        # Shape: [16]

    # Supervision
    "overall_target": overall_score,      # Scalar in [0, 1]
    "dimension_target": dimension_scores, # Shape: [4]
    "class_target": class_label,          # 0.0 or 1.0
}
```

The dataset file can contain either a list of sample dictionaries or a dictionary with a `samples` field:

```python
import torch

torch.save(samples, "MM-MCLI-Structure.pt")
# Alternative container form:
# torch.save({"samples": samples}, "MM-MCLI-Structure.pt")
```

### 4.4 Run K-Fold Evaluation

```bash
python cross_validate.py \
    --data /path/to/MM-MCLI-Structure.pt \
    --folds 5 \
    --epochs 80 \
    --device cuda \
    --output structure_cv.json
```

For MM-MCLI-Affect:

```bash
python cross_validate.py \
    --data /path/to/MM-MCLI-Affect.pt \
    --folds 5 \
    --epochs 80 \
    --device cuda \
    --output affect_cv.json
```

K-fold evaluation is provided as an additional robustness protocol. Results corresponding to the study's main experimental protocol must use the **student-disjoint 7:1:2 partition** described in Section 2.4.

### 4.5 Front-End Encoders

`backbones.py` provides modules for constructing the representations required by the SFIR-Net core:

```python
from backbones import (
    ScaleEncoder,
    BackgroundEncoder,
    ChineseRobertaEncoder,
    ResNet18TemporalEncoder,
)

scale_encoder = ScaleEncoder(output_dim=32)
text_encoder = ChineseRobertaEncoder(output_dim=128)
question_encoder = ChineseRobertaEncoder(output_dim=64)
face_encoder = ResNet18TemporalEncoder(
    output_dim=128,
    transformer_heads=4,
    transformer_layers=2,
    dropout=0.30,
)
```

`ChineseRobertaEncoder` uses `hfl/chinese-roberta-wwm-ext`. The pretrained model must be available through the local model cache or an accessible model repository when the encoder is initialized.

### 4.6 Training Protocol

The study uses AdamW optimization for 80 epochs with a batch size of 16. The default configuration is defined in `config.py`. The training and evaluation utilities maintain deterministic seeds across Python, NumPy, PyTorch, and CUDA where supported.

---

## 5. Requirements

### 5.1 Software Environment

| Component | Version / Setting |
|---|---|
| Operating system | Windows 11 Pro |
| Python | **3.10** |
| PyTorch | **2.2.1** |
| CUDA | **12.1** |
| Transformers | **4.41** |
| OpenCV | **4.9** |

### 5.2 Hardware Environment

| Component | Specification |
|---|---|
| CPU | Intel Core i7-13700F |
| Memory | 64 GB |
| GPU | NVIDIA GeForce RTX 4090, 24 GB |

### 5.3 Python Dependencies

```text
torch==2.2.1
torchvision==0.17.1
transformers==4.41.*
numpy
scipy
scikit-learn
opencv-python
```

GPU acceleration is appropriate for pretrained text and visual encoders and full-scale model training. The feature-level SFIR-Net core also supports CPU execution.

### 5.4 Training Hyperparameters

| Hyperparameter | Value |
|---|---:|
| Batch size | 16 |
| Epochs | 80 |
| Optimizer | AdamW |
| Initial learning rate | 2e-5 |
| Weight decay | 0.01 |
| Dropout | 0.30 |
| Semantic assignment temperature | 0.08 |
| Semantic-facial consistency weight | 0.40 |
| Discrepancy tolerance | 0.35 |
| Dimension-profile loss weight | 1.00 |
| Semantic-stability loss weight | 0.10 |

The classification-loss coefficient is exposed as `lambda_cls` in `SFIRConfig` and is set to **1.0** in the implementation.

---

## 6. Methodology

### 6.1 Overall Architecture

```mermaid
flowchart LR
    A[Scale Responses] --> D[Four-Dimensional Identity Anchors]
    B[Question Context] --> D

    C[Open-Ended Text] --> E[Semantic Segment Encoding]
    D --> F[Dimension-Aware Soft Attribution]
    E --> F
    F --> G[Reliability-Weighted Semantic Evidence]

    H[Interview Frames] --> I[ResNet-18 + Temporal Transformer]
    B --> J[Context-Aware Temporal Selection]
    G --> J
    I --> J
    J --> K[Raw Facial Evidence]

    G --> L[Common-Space Alignment]
    K --> L
    M[Language Background] --> L
    L --> N[Discrepancy and Visual Reliability]
    N --> O[Continuous Facial Calibration]

    D --> P[Reliability-Aware Fusion]
    G --> P
    O --> P
    P --> Q[Student-Level Representation]

    Q --> R[Overall Score]
    Q --> S[Four-Dimensional Profile]
    Q --> T[High-Identification Probability]
```

### 6.2 Dimension-Aware Semantic Evidence Attribution

Scale information and question context are projected into a shared semantic space to construct four identity anchors. Each open-ended text segment is softly assigned across the four dimensions according to its semantic compatibility with the anchors. Segment reliability is estimated independently and combined with the assignment weights so that dimension-level semantic evidence reflects both relevance and evidence quality.

A semantic-stability objective constrains segment-level polarity around the reliability-weighted dimensional polarity, reducing sensitivity to transient affective fluctuations in individual response segments.

### 6.3 Context-Aware Facial Evidence Calibration

The facial branch uses ResNet-18 for frame-level representation learning and a two-layer temporal Transformer for temporal modeling. Question context and dimension-level semantic evidence jointly determine temporal attention over the facial sequence, allowing the model to emphasize intervals that are relevant to the current identity dimension.

Semantic evidence, facial evidence, and language-background information are projected into a common space. Semantic-facial discrepancy and visual reliability are then used to calculate a continuous retention coefficient. This mechanism attenuates uncertain or semantically unsupported facial cues without imposing binary removal.

### 6.4 Reliability-Aware Fusion

For each identity dimension, the model integrates the scale anchor, semantic evidence, and calibrated facial evidence through a dimension-specific mapping. Semantic reliability, visual reliability, and the discrepancy retention coefficient determine the contribution of each dimension to the final student-level representation.

This representation supports three prediction tasks:

1. overall identification-score regression;
2. four-dimensional profile regression; and
3. high-identification classification.

### 6.5 Joint Optimization

The complete objective combines:

- overall-score regression loss;
- dimensional-profile regression loss;
- binary classification loss;
- semantic-facial consistency loss; and
- semantic-stability loss.

The consistency term uses a stop-gradient copy of visual reliability so that the consistency objective cannot reduce its own penalty by directly suppressing the reliability estimate.

### 6.6 Reproducibility Controls

The implementation includes the following controls:

- student-level sample identifiers;
- explicit masks for variable-length text and facial sequences;
- validation of finite tensor values and target ranges;
- class-support checks before stratified K-fold evaluation;
- normalized semantic assignment, evidence weighting, temporal attention, and dimension fusion weights;
- gradient clipping during optimization; and
- fixed random seeds for Python, NumPy, PyTorch, and CUDA.

---

## 7. Citations

Academic work using SFIR-Net should cite the model paper and the software archive.

### SFIR-Net

```bibtex
@misc{zheng2026sfirnet,
  author = {Yan Zheng},
  title  = {SFIR-Net: Context-Aware Visual--Semantic Representation Learning for Reliable Multidimensional Language-Identity Quantification from Interview Videos},
  year   = {2026}
}
```

### Software Archive

```bibtex
@software{zheng2026sfirnet_code,
  author = {Yan Zheng},
  title  = {SFIR-Net Source Code},
  year   = {2026},
  publisher = {Figshare},
  doi    = {10.6084/m9.figshare.33159467},
  url    = {https://doi.org/10.6084/m9.figshare.33159467}
}
```

Published experimental results should state the dataset, partition protocol, preprocessing procedure, random seeds, encoder settings, and any modifications to the original SFIR-Net configuration.

---

## 8. License & Contribution Guidelines

### 8.1 License

The SFIR-Net source code is distributed under the **MIT License**. The license applies to the source code in this repository and does not grant rights to participant-level interview data, facial images, transcripts, annotations, pretrained third-party models, or other externally licensed resources.

Use of third-party software and pretrained models remains subject to their respective licenses and terms of use. Access to human-participant data remains subject to the ethical approvals, consent conditions, and data-governance requirements under which the data were collected.

### 8.2 Contributions

Contributions that improve correctness, reproducibility, documentation, computational efficiency, or experimental robustness are welcome.

Contributors should:

1. create a dedicated branch for each modification;
2. maintain consistency with the notation and terminology used by SFIR-Net;
3. preserve student-level separation and multimodal alignment in data-processing changes;
4. include appropriate validation when modifying model equations, masks, losses, metrics, or data loading;
5. document methodological changes separately from implementation-level improvements; and
6. submit changes through a pull request with a concise technical description.

Participant videos, facial images, transcripts, private annotations, personally identifiable information, and sensitive metadata must not be committed to the public repository.

### 8.3 Responsible Use

Users of this repository are responsible for complying with applicable privacy, informed-consent, institutional-review, and data-protection requirements. Model outputs should be interpreted as computational measurements for research analysis rather than definitive judgments about individual learners.

---

<div align="center">

**SFIR-Net** · Structured Semantic Evidence · Reliable Facial Calibration · Interpretable Multimodal Fusion

</div>
