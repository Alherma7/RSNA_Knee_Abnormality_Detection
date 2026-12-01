# RSNA Knee Abnormality Detection
<img width="559" height="280" alt="header" src="https://github.com/user-attachments/assets/1d5f97a3-e23f-4966-9797-75a20c2ff4fa" />

Detect 12 clinical findings in multiplanar knee MRI, training with a
small subset of officially-labeled ("gold") studies plus the rest
labeled only from free-text radiology reports. Metric: **macro
ROC-AUC** (unweighted mean of the 12 per-finding AUCs).

**Status: closed (competition ended 2026-10-22; last experiment 2026-09-01).**

**Final result:** private 0.837 / public
0.849, rank #4958 of 6,425. Retrospective — what worked, where we went
wrong, what the winners did and lessons for next time:
[alherma7.github.io/RSNA_Knee_Abnormality_Detection](https://alherma7.github.io/RSNA_Knee_Abnormality_Detection/)
(source: `docs/index.html`).

See `RESOURCES.md` for every technique's source. The sections below are
the project's working log, kept as it stood at close.

Working convention: code is validated in `notebooks/` before moving to
`src/`. No `src/` function is considered done until it has: (a) a
docstring citing its source, (b) validation against this project's
metric, (c) a measured improvement over a baseline, and (d) a test in
`tests/`.

## Key fact that drives the design

Of 4,407 training studies, only a small subset (58, confirmed exact)
has official labels; the rest have only the report. Also, `train.csv`
has a `Report` column but `test.csv` does not — text only exists at
train time. Direct consequence: report text is a training-label source
(weak supervision), never a model input at inference.
# RSNA Knee Abnormality Detection

<img width="559" height="280" alt="RSNA Knee Abnormality Detection" src="https://github.com/user-attachments/assets/1d5f97a3-e23f-4966-9797-75a20c2ff4fa" />

A deep learning model that detects 12 clinical findings in knee MRI, built
for Kaggle's 2026 RSNA competition.

**[Read the full retrospective →](https://alherma7.github.io/RSNA_Knee_Abnormality_Detection/)**

## The problem

Predict ligament injuries, meniscus tears, osteoarthritis, effusion and
other findings from each MRI study. The metric is the mean ROC-AUC over
the 12 findings.

Only 58 of the 4,407 training studies have expert labels. The rest have
free-text reports in nine languages, and the test set has no reports, so
text can help create training labels but can't be a model input.

## Results

| Model | Local AUC* | Public score |
|---|---|---|
| Single-view baseline, regex report labels | 0.571 | 0.596 |
| DINOv2 + attention over 6 MRI series | 0.751 | 0.834 |
| **Final: 3 slice groups per series** | **0.801** | **0.849** |

Final private score: **0.837** (rank 4,958 of 6,425).

*Cross-validated, on the 58 expert-labeled studies.

## How it works

1. **Select and order:** sort each study's series into 6 plane/contrast
   slots, with slices in anatomical order.
2. **Prepare:** crop to 130 mm, resize to 224 px and take 3 groups of
   3 slices per slot, giving up to 18 inputs per study.
3. **Predict:** a fine-tuned DINOv2-small encodes each input, and one
   attention query per finding weighs the evidence.
4. **Ensemble:** average the 4 cross-validation models.

Training combines the 58 expert-labeled studies with published
LLM-generated report labels. The image cache and several preprocessing
steps build on public Kaggle work, credited in [RESOURCES.md](RESOURCES.md).

## What made the difference

- **Better labels:** published LLM labels scored 0.893 AUC against the
  experts, versus 0.686 for my regex labeler.
- **Correct slice order:** the original sort was wrong in 41 of 58
  expert-labeled studies.
- **Honest validation:** grouping folds by scanner and report template
  removed leakage affecting 99.8% of studies.
- **Inference check:** comparing live decoding with the training cache
  caught a normalization bug before submission.

## What I learned

The main limit was label quality. I kept improving the model, while top
teams kept improving their labels and used more slices at higher
resolution. I also used only 3 submissions and stopped 7 weeks early.

## Repository

| Path | Contents |
|---|---|
| `notebooks/` | Experiments, training and Kaggle submission |
| `src/` | Reusable data, model and evaluation code |
| `tests/` | Unit tests |
| `docs/` | Retrospective, design specs and plans |
| `RESOURCES.md` | Sources and credits |

