# =========================
# Imports
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from Functions import (
    load_dataset,
    select_top_4_features_per_task,
)

df = pd.read_csv("Project C - Dataset.csv", sep=";")

# Select columns that start with "Task"
task_cols = [col for col in df.columns if col.startswith("Task")]

# IQR-based filtering for each column

# Copy BEFORE filtering
df_before = df.copy()
for _ in range(3):
    for col in task_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 0.5 * IQR
        upper_bound = Q3 + 0.5 * IQR

        # Keep only values within the bounds
        df_after = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

df = df_after.copy()
top_features = select_top_4_features_per_task(df)
n_vars = len(task_cols)

fig, axes = plt.subplots(
    nrows=n_vars,
    ncols=2,
    figsize=(10, 3 * n_vars)
)

for i, col in enumerate(task_cols):

    # BEFORE
    sns.boxplot(
        x=df_before[col],
        ax=axes[i, 0],
        color="lightgray"
    )
    axes[i, 0].set_title(f"{col} - Before")
    axes[i, 0].set_xlabel("")

    # AFTER
    sns.boxplot(
        x=df_after[col],
        ax=axes[i, 1],
        color="lightblue"
    )
    axes[i, 1].set_title(f"{col} - After")
    axes[i, 1].set_xlabel("")

plt.tight_layout()
plt.show()

# =========================
# Input variables
# =========================
input_features = [
    'Subject_Height',
    'Subject_Sex',
    'Subject_Category',
    'Real or VR',
    'Nb_parts_assembled'
]

# ==============================
# Variable encoding
# ==============================
from sklearn.decomposition import PCA

df_task = df[[c for c in df.columns if c.startswith('Task1')]]
pca = PCA(n_components=4)
pca.fit(df_task.fillna(0))

loadings = np.abs(pca.components_).sum(axis=0)
sorted_idx = np.argsort(loadings)[::-1]

plt.figure(figsize=(8, 4))
plt.bar(range(len(df_task.columns)), loadings[sorted_idx])
plt.xticks(range(len(df_task.columns)), df_task.columns[sorted_idx],
           rotation=45, ha='right')
plt.title('Feature Importance from PCA (Task 1)')
plt.show()

# Sex → binary
df['Subject_Sex'] = df['Subject_Sex'].map({
    'Male': 0,
    'Female': 1
})

# Working condition → categorical (Real / VR)
df['Real or VR'] = (
    df['Real or VR']
    .astype('category')
    .cat.codes
)

# Professional category → nominal categorical
df['Subject_Category'] = (
    df['Subject_Category']
    .astype('category')
    .cat.codes
)

numerical_features = [
    'Subject_Height',
    'Nb_parts_assembled'
]

scaler = StandardScaler()
df[numerical_features] = scaler.fit_transform(df[numerical_features])

for col in numerical_features:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f'Normalized distribution of {col}')
    plt.show()

# =========================
# Multi-output regression model
# =========================
def train_regression_model_multioutput(
    df: pd.DataFrame,
    task: str,
    input_features: list,
    top_features: list,
    n_epochs=200,
    batch_size=10,
    val_split=0.2
):
    """
    Trains a multi-output regression model for a specific task
    using a validation split to detect overfitting.

    Args:
        df: DataFrame containing the data.
        task: Task name (Task1, Task2, etc.).
        input_features: List of input feature columns.
        top_features: List of output columns to predict.
        n_epochs: Number of training epochs.
        batch_size: Batch size.
        val_split: Fraction of data used for validation.

    Returns:
        model: Trained model.
        scaler_X: StandardScaler used for input features.
        scaler_y: StandardScaler used for output variables.
        history: Training history.
        metrics: Dictionary containing R² and MAE per variable.
    """

    print(f"\n==============================")
    print(f" Multi-output regression for {task}")
    print(f"==============================")

    if not isinstance(top_features, list):
        raise ValueError(f"top_features must be a list, not {type(top_features)}")

    # Prepare data
    X = df[input_features].fillna(0).values
    y = df[top_features].fillna(0).values

    # Normalize inputs and outputs
    scaler_X = StandardScaler()
    X = scaler_X.fit_transform(X)

    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y)

    # Train / validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_scaled, test_size=val_split, random_state=42
    )

    # Build model
    model = Sequential([
        Dense(100, activation='relu', input_shape=(X.shape[1],)),
        Dropout(0.3),
        Dense(100, activation='relu'),
        Dense(100, activation='relu'),
        Dense(100, activation='relu'),
        Dense(100, activation='relu'),
        Dense(y.shape[1])
    ])

    model.compile(optimizer='adam', loss='mse')

    # Early stopping
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=n_epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1
    )

    # Predictions on training data
    y_pred_scaled = model.predict(X_train)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_original = scaler_y.inverse_transform(y_train)

    # Metrics
    metrics = {}
    for i, col in enumerate(top_features):
        r2 = r2_score(y_original[:, i], y_pred[:, i])
        mae = mean_absolute_error(y_original[:, i], y_pred[:, i])
        metrics[col] = {'R2': r2, 'MAE': mae}
        print(f"\n▶ {col} R²: {r2:.3f}, MAE: {mae:.3f}")

    return model, scaler_X, scaler_y, history, metrics

# ==========================================
# Multi-output training for all tasks
# ==========================================
tasks = ['Task1', 'Task2', 'Task3', 'Task4', 'Task5']
final_models = {}
all_metrics = {}
all_histories = {}

for task in tasks:
    top_features_task = top_features[task]

    model, scaler_X, scaler_y, history, metrics = train_regression_model_multioutput(
        df,
        task,
        input_features,
        top_features_task,
        n_epochs=10000,
        batch_size=10
    )

    final_models[task] = {
        'model': model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'top_features': top_features_task
    }

    all_metrics[task] = metrics
    all_histories[task] = history

# ==========================================
# Plot training and validation loss
# ==========================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, task in enumerate(tasks):
    history = all_histories[task]

    axes[i].plot(history.history['loss'], marker='o', label='Train Loss')
    axes[i].plot(history.history['val_loss'], marker='x',
                 linestyle='--', label='Validation Loss')

    axes[i].set_title(f'{task} - Train vs Validation Loss')
    axes[i].set_ylabel('MSE')
    axes[i].grid(True)
    axes[i].legend()

# Disable unused subplot if necessary
if len(tasks) < len(axes):
    for j in range(len(tasks), len(axes)):
        axes[j].axis('off')

# Shared x-label
for ax in axes[-3:]:
    ax.set_xlabel('Epoch')

plt.tight_layout()
plt.show()

# ==========================================
# Plot R² per variable (all tasks)
# ==========================================
all_features = sorted({f for m in all_metrics.values() for f in m.keys()})

plt.figure(figsize=(12, 6))
for task in tasks:
    r2_scores = [all_metrics[task].get(f, {'R2': 0})['R2'] for f in all_features]
    plt.plot(all_features, r2_scores, marker='o', label=task)

plt.title('R² per Variable (All Tasks)')
plt.ylabel('R²')
plt.xlabel('Variables')
plt.xticks(rotation=45, ha='right')
plt.ylim(0, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ==========================================
# Plot MAE per variable (all tasks)
# ==========================================
plt.figure(figsize=(12, 6))
for task in tasks:
    mae_scores = [all_metrics[task].get(f, {'MAE': 0})['MAE'] for f in all_features]
    plt.plot(all_features, mae_scores, marker='o', label=task)

plt.title('MAE per Variable (All Tasks)')
plt.ylabel('MAE')
plt.xlabel('Variables')
plt.xticks(rotation=45, ha='right')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
