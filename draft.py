import re
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, recall_score
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("Project C - Dataset.csv")
y = df["Quality_Suit"].astype(int)

METRIC = "standard_deviation"

def find_task_cols(columns, side=None, joint=None, metric=METRIC):
    pattern = r"^Task[1-5]_"
    if side:
        pattern += side + "_"
    if joint:
        pattern += re.escape(joint) + "_"
    pattern += re.escape(metric) + r"$"
    return [c for c in columns if re.match(pattern, c)]

cols = df.columns

neck_cols = find_task_cols(cols, joint="Neck")

rf_cols = find_task_cols(cols, side="Right", joint="arm_flexion")
lf_cols = find_task_cols(cols, side="Left",  joint="arm_flexion")
ra_cols = find_task_cols(cols, side="Right", joint="arm_abduction")
la_cols = find_task_cols(cols, side="Left",  joint="arm_abduction")

def mean_across_tasks(df, col_list, name):
    if not col_list:
        raise ValueError(f"No columns found for {name}. Check naming.")
    return df[col_list].mean(axis=1)

# Features = mean standard deviation across the 5 tasks
X = pd.DataFrame({
    "neck_sd_mean": mean_across_tasks(df, neck_cols, "Neck"),
    "R_flex_sd_mean": mean_across_tasks(df, rf_cols, "Right arm flexion"),
    "L_flex_sd_mean": mean_across_tasks(df, lf_cols, "Left arm flexion"),
    "R_abd_sd_mean":  mean_across_tasks(df, ra_cols, "Right arm abduction"),
    "L_abd_sd_mean":  mean_across_tasks(df, la_cols, "Left arm abduction"),
})

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Draft model
clf = LogisticRegression(class_weight="balanced", max_iter=2000)
clf.fit(X_train, y_train)

# Evaluation
y_pred = clf.predict(X_test)

print("Confusion matrix (0=invalid,1=valid):")
print(confusion_matrix(y_test, y_pred))

print("Recall invalid (0):", recall_score(y_test, y_pred, pos_label=0))

print("\nClassification report:")
print(classification_report(y_test, y_pred, digits=3))
