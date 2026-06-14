# Project C — Posture & Ergonomics Analysis (Real vs VR)

> Homework for the course **Tools for Integration** (KIMP_UE2), 5th year.
> Machine-learning analysis of motion-capture data recorded during industrial
> assembly tasks performed under two conditions: a **Real** workstation and a
> **Virtual Reality (VR)** simulation.

## Overview

During the experiment, subjects assembled parts across **5 successive tasks**
while wearing a motion-capture suit. For each task and each body joint, the
range of motion was summarised with descriptive statistics (min, max, mean,
median, standard deviation). The goal of this project is to use that data to:

1. **Classify the validity of a recording** (`Quality_Suit`) — *Model 1*.
2. **Classify the working condition** Real vs VR (`Real or VR`) — *Model 2*.
3. **Predict posture variables** of each task from the subject's profile — *Model 3*.

A custom **feature-selection pipeline** (`Functions.py`) is used to reduce the
206 raw columns down to the few most informative features per task before any
model is trained.

## Dataset

`Project C - Dataset.csv` — **948 observations × 206 columns**, separator `;`.

**Base / context columns**

| Column | Description |
|---|---|
| `Subject_Height` | Subject height |
| `Subject_Category` | Professional category of the subject |
| `Subject_Sex` | `Male` / `Female` |
| `Real or VR` | Working condition (Real workstation or VR simulation) |
| `Quality_Suit` | Whether the motion-capture recording is valid (target of Model 1) |
| `Nb_parts_assembled` | Number of parts assembled |

**Posture columns** follow the naming convention:

```
Task{1..5}_{Joint}_{statistic}
```

- **Joints**: right/left arm flexion, right/left arm abduction, right/left lower
  arm, neck, hips, etc.
- **Statistics**: `min`, `max`, `moy` (mean), `median`, `standard_deviation`.

`Data_filtrated.csv` is the **reduced dataset** produced by the feature-selection
pipeline (base columns + the features kept for each task).

> **Note on privacy:** subject data is anonymised (only height, sex and
> professional category are stored; no names or identifiers).

## Repository structure

```
.
├── Functions.py          # Feature-selection pipeline (shared by the models)
├── Model1.py             # ANN classifier — Quality_Suit (recording validity)
├── Model2.py             # ANN classifier — Real vs VR condition
├── Model3.py             # ANN multi-output regression — posture prediction
├── draft.py              # Early baseline experiment (logistic regression)
├── Project C - Dataset.csv   # Raw dataset (948 × 206)
├── Data_filtrated.csv        # Reduced dataset (output of the pipeline)
├── Rapport IA.pdf            # Project report
├── requirements.txt
└── README.md
```

## Methodology

### Feature selection (`Functions.py`)

For each task the pipeline combines four complementary methods and keeps only
the features that survive all of them:

1. **Correlation filtering** — detect highly correlated feature pairs
   (`|r| ≥ threshold`) to remove redundancy between inputs.
2. **PCA ranking** — rank features by `Σ(|loading| × explained_variance_ratio)`
   over the first principal components.
3. **Random Forest importance** — impurity-based importance from a
   `RandomForestClassifier` (target-aware).
4. **Statistical significance tests** — on the `standard_deviation` features,
   compare the two target groups (Shapiro normality test → Welch *t*-test if
   normal, otherwise Mann–Whitney U), reporting effect sizes (Cohen's *d* /
   Cliff's delta).

**Final selection:** keep features that are *supported* by PCA/RF **and** belong
to a joint that is *statistically significant* (from the std tests), then remove
remaining redundancy using the correlation pairs.

### Model 1 — `Model1.py` (classification: `Quality_Suit`)

A Keras `Sequential` ANN trained **per task** to predict whether a recording is
valid. Includes optional **Stratified K-Fold** cross-validation
(`k ∈ {3,5,7,10}`), `class_weight="balanced"` for imbalance, early stopping, and
plots of the F1 / loss learning curves and the confusion matrix.

### Model 2 — `Model2.py` (classification: `Real or VR`)

ANN trained **per task** to classify the working condition, on the subset of
valid recordings (`Quality_Suit == 1`). Adds **IQR-based outlier filtering** on
the task columns and uses task-specific architectures and epoch budgets.

### Model 3 — `Model3.py` (regression: posture prediction)

A multi-output ANN that predicts the **top-4 PCA posture variables** of each
task from the subject profile (`Subject_Height`, `Subject_Sex`,
`Subject_Category`, `Real or VR`, `Nb_parts_assembled`). Reports **R²** and
**MAE** per variable and plots train/validation loss curves.

## Getting started

Requires **Python 3.11+**.

```bash
# 1) (optional) create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2) install dependencies
pip install -r requirements.txt

# 3) run a model (each script has its own __main__ block)
python Model1.py
python Model2.py
python Model3.py
```

Each script reads `Project C - Dataset.csv` from the current directory, so run
them from the repository root.

## Author

**Luis J. Parra** — [@LuisJParraM](https://github.com/LuisJParraM)
