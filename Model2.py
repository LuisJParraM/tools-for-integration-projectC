# =========================
# Imports
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Import your pipeline
from Functions import (
    load_dataset,
    run_all_methods_per_task,
    encode_binary_target
)

# =========================
# Task-specific hyperparameters
# =========================
TASK_CONFIG = {
    1: {
        "n_epochs": 100,
        "layers": [16, 8]
    },
    2: {
        "n_epochs": 100,
        "layers": [16, 8]
    },
    3: {
        "n_epochs": 50,
        "layers": [8, 4]
    },
    4: {
        "n_epochs": 50,
        "layers": [8, 4]
    },
    5: {
        "n_epochs": 50,
        "layers": [8, 4]
    }
}


# =========================
# Final ANN per task
# =========================
def train_final_model_per_task(
    df: pd.DataFrame,
    task_id: int,
    results: dict,
    target_col: str = "Real or VR",
    batch_size: int = 16,
    val_size: float = 0.2,
    random_state: int = 42,
    patience: int = 10
):

    # =========================
    # Task-specific config
    # =========================
    config = TASK_CONFIG.get(task_id)
    if config is None:
        raise ValueError(f"No configuration found for Task {task_id}")

    n_epochs = config["n_epochs"]
    layer_sizes = config["layers"]

    print(f"[Task {task_id}] Config → epochs={n_epochs}, layers={layer_sizes}")

    # =========================
    # Selected features
    # =========================
    cols = results[task_id]["final_selected_features"]
    if not cols:
        raise ValueError(f"No selected features for Task {task_id}")

    X = df[cols].fillna(0).values
    y = encode_binary_target(df, target_col).values

    # =========================
    # Train / validation split
    # =========================
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=val_size,
        random_state=random_state,
        stratify=y
    )

    # =========================
    # Scaling
    # =========================
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # =========================
    # ANN model (dynamic)
    # =========================
    model = Sequential()
    model.add(Dense(layer_sizes[0], activation="relu", input_shape=(X_train.shape[1],)))
    model.add(Dropout(0.2))

    for units in layer_sizes[1:]:
        model.add(Dense(units, activation="relu"))
        model.add(Dropout(0.2))

    model.add(Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy")

    # =========================
    # Early stopping
    # =========================
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        min_delta=1e-4,
        mode="min",
        restore_best_weights=True,
        verbose=1
    )

    # =========================
    # Histories
    # =========================
    f1_train_history = []
    f1_val_history = []
    loss_train_history = []
    loss_val_history = []

    # =========================
    # Training loop
    # =========================
    for epoch in range(n_epochs):
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=1,
            batch_size=batch_size,
            verbose=0,
            callbacks=[early_stop]
        )

        loss_train_history.append(history.history["loss"][0])
        loss_val_history.append(history.history["val_loss"][0])

        y_train_pred = (model.predict(X_train, verbose=0) > 0.5).astype(int).ravel()
        y_val_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int).ravel()

        f1_train_history.append(f1_score(y_train, y_train_pred, average="weighted"))
        f1_val_history.append(f1_score(y_val, y_val_pred, average="weighted"))

        if model.stop_training:
            print(f"[Task {task_id}] Early stopping at epoch {epoch+1}")
            break

    # =========================
    # Plots
    # =========================
    plt.figure(figsize=(9, 5))
    plt.plot(f1_train_history, label="F1 Train")
    plt.plot(f1_val_history, label="F1 Validation", linestyle="--")
    plt.title(f"F1 Learning Curve – Task {task_id}")
    plt.xlabel("Epoch")
    plt.ylabel("F1-score (weighted)")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.plot(loss_train_history, label="Train Loss")
    plt.plot(loss_val_history, label="Validation Loss", linestyle="--")
    plt.title(f"Loss Curve – Task {task_id}")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.legend()
    plt.tight_layout()
    plt.show()

    y_val_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int).ravel()
    cm = confusion_matrix(y_val, y_val_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Pred Real", "Pred VR"],
        yticklabels=["True Real", "True VR"]
    )
    plt.title(f"Confusion Matrix – Task {task_id}")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.show()

    return model, scaler, {
        "f1_train": f1_train_history,
        "f1_val": f1_val_history,
        "loss_train": loss_train_history,
        "loss_val": loss_val_history,
        "confusion_matrix": cm
    }

# =========================
# Main execution
# =========================
if __name__ == "__main__":

    TARGET = "Real or VR"

    # 1) Load dataset
    df = load_dataset("Project C - Dataset.csv")
    df = df[df["Quality_Suit"] == 1].reset_index(drop=True)
    
    task_cols = [col for col in df.columns if col.startswith("Task")]

    # Filtrado usando IQR para cada columna


    # Copia ANTES del filtrado
    df_before = df.copy()
    for _ in range(3):
        for col in task_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 0.5 * IQR
            upper_bound = Q3 + 0.5 * IQR
    
    # Mantener solo valores dentro de los límites
    df_after = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

    df = df_after.copy()
    
    # 2) Feature selection pipeline
    results = run_all_methods_per_task(
        df,
        target=TARGET,
        corr_threshold=0.90,
        pca_components=4,
        top_k=10,
        std_alpha=0.05
    )

    # 3) Train final model per task
    final_models = {}
    final_scalers = {}
    final_metrics = {}

    for task_id in [1, 2, 3, 4, 5]:
        print(f"\n================ TASK {task_id} =================")

        model, scaler, metrics = train_final_model_per_task(
            df=df,
            task_id=task_id,
            results=results,
            target_col=TARGET
        )
        
        final_models[task_id] = model
        final_scalers[task_id] = scaler
        final_metrics[task_id] = metrics
