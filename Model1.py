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
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import StratifiedKFold

from Functions import (
    load_dataset,
    run_all_methods_per_task,
    encode_binary_target
)

# =========================
# Task-specific architecture
# =========================
TASK_CONFIG = {
    1: {"layers": [16, 8]},
    2: {"layers": [16, 8]},
    3: {"layers": [16, 8]},
    4: {"layers": [16, 8]},
    5: {"layers": [16, 8]},
}

def kfold_validation_per_task(
    df,
    task_id,
    results,
    target_col="Quality_Suit",
    k_values=[3, 5, 7, 10],
    max_epochs=100,
    batch_size=16,
    patience=10,
    random_state=42,
    metric="f1"  # "f1" or "loss"
):

    print(f"\n================ K-FOLD VALIDATION – TASK {task_id} =================")

    # -------------------------
    # Data
    # -------------------------
    cols = results[task_id]["final_selected_features"]
    X = df[cols].fillna(0).values
    y = encode_binary_target(df, target_col).values

    layer_sizes = TASK_CONFIG[task_id]["layers"]

    k_results = []

    # -------------------------
    # Loop over K values
    # -------------------------
    for k in k_values:

        print(f"\n[Task {task_id}] Running {k}-Fold CV")

        skf = StratifiedKFold(
            n_splits=k,
            shuffle=True,
            random_state=random_state
        )

        fold_f1 = []
        fold_loss = []

        # -------------------------
        # K-Fold loop
        # -------------------------
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):

            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Scaling
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)

            # Class weights
            class_weights = compute_class_weight(
                class_weight="balanced",
                classes=np.unique(y_train),
                y=y_train
            )
            class_weight_dict = dict(zip(np.unique(y_train), class_weights))

            # Model
            model = Sequential()
            model.add(Dense(layer_sizes[0], activation="relu",
                            input_shape=(X_train.shape[1],)))
            model.add(Dropout(0.2))

            for u in layer_sizes[1:]:
                model.add(Dense(u, activation="relu"))
                model.add(Dropout(0.2))

            model.add(Dense(1, activation="sigmoid"))
            model.compile(
                optimizer="adam",
                loss="binary_crossentropy"
            )

            early_stop = EarlyStopping(
                monitor="val_loss",
                patience=patience,
                min_delta=1e-4,
                restore_best_weights=True,
                verbose=0
            )

            history = model.fit(
                X_train,
                y_train,
                validation_data=(X_val, y_val),
                epochs=max_epochs,
                batch_size=batch_size,
                verbose=0,
                callbacks=[early_stop],
                class_weight=class_weight_dict
            )

            # Metrics
            y_val_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int)

            f1 = f1_score(y_val, y_val_pred, average="weighted")
            loss = np.min(history.history["val_loss"])

            fold_f1.append(f1)
            fold_loss.append(loss)

            print(f"  Fold {fold}/{k} | F1={f1:.4f} | Loss={loss:.4f}")

        # -------------------------
        # Store results
        # -------------------------
        k_results.append({
            "k": k,
            "f1_mean": np.mean(fold_f1),
            "f1_std": np.std(fold_f1),
            "loss_mean": np.mean(fold_loss),
            "loss_std": np.std(fold_loss)
        })

    # -------------------------
    # Plot
    # -------------------------
    ks = [r["k"] for r in k_results]

    if metric == "f1":
        values = [r["f1_mean"] for r in k_results]
        stds   = [r["f1_std"] for r in k_results]
        ylabel = "F1-score"
        title  = f"K-Folds vs F1 – Task {task_id}"
    else:
        values = [r["loss_mean"] for r in k_results]
        stds   = [r["loss_std"] for r in k_results]
        ylabel = "Validation Loss"
        title  = f"K-Folds vs Loss – Task {task_id}"

    plt.figure(figsize=(8,5))
    plt.errorbar(ks, values, yerr=stds, fmt="o-", capsize=5)
    plt.xlabel("Number of Folds (K)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.show()

    return k_results
# =========================
# Final ANN per task (CORRECT)
# =========================
def train_final_model_per_task(
    df,
    task_id,
    results,
    target_col="Quality_Suit",
    max_epochs=100,
    batch_size=16,
    val_size=0.2,
    patience=10,
    random_state=42
):

    print(f"\n================ TASK {task_id} =================")

    # -------------------------
    # Architecture
    # -------------------------
    layer_sizes = TASK_CONFIG[task_id]["layers"]
    print(f"[Task {task_id}] Layers: {layer_sizes}")

    # -------------------------
    # Data
    # -------------------------
    cols = results[task_id]["final_selected_features"]
    X = df[cols].fillna(0).values
    y = encode_binary_target(df, target_col).values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, stratify=y, random_state=random_state
    )

    # -------------------------
    # Class weights
    # -------------------------
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(zip(np.unique(y_train), class_weights))
    print(f"[Task {task_id}] Class weights: {class_weight_dict}")

    # -------------------------
    # Scaling
    # -------------------------
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # -------------------------
    # Model
    # -------------------------
    model = Sequential()
    model.add(Dense(layer_sizes[0], activation="relu",
                    input_shape=(X_train.shape[1],)))
    model.add(Dropout(0.2))

    for u in layer_sizes[1:]:
        model.add(Dense(u, activation="relu"))
        model.add(Dropout(0.2))

    model.add(Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy")

    # -------------------------
    # Early stopping
    # -------------------------
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        min_delta=1e-4,
        restore_best_weights=True,
        verbose=1
    )

    # -------------------------
    # Histories (REAL)
    # -------------------------
    f1_train, f1_val = [], []
    loss_train, loss_val = [], []

    # -------------------------
    # Training loop (CORRECT)
    # -------------------------
    for epoch in range(max_epochs):

        hist = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=1,
            batch_size=batch_size,
            verbose=0,
            callbacks=[early_stop],
            class_weight=class_weight_dict
        )

        # Loss
        loss_train.append(hist.history["loss"][0])
        loss_val.append(hist.history["val_loss"][0])

        # F1 per epoch (KEY FIX)
        y_train_pred = (model.predict(X_train, verbose=0) > 0.5).astype(int)
        y_val_pred   = (model.predict(X_val, verbose=0) > 0.5).astype(int)

        f1_train.append(f1_score(y_train, y_train_pred, average="weighted"))
        f1_val.append(f1_score(y_val, y_val_pred, average="weighted"))

        if model.stop_training:
            print(f"[Task {task_id}] Early stopping at epoch {epoch+1}")
            break

    # -------------------------
    # Plots
    # -------------------------
    plt.figure(figsize=(9,5))
    plt.plot(f1_train, label="F1 Train")
    plt.plot(f1_val, label="F1 Validation", linestyle="--")
    plt.ylim(0,1)
    plt.title(f"F1 Learning Curve – Task {task_id}")
    plt.xlabel("Epoch")
    plt.ylabel("F1-score")
    plt.legend()
    plt.show()

    plt.figure(figsize=(9,5))
    plt.plot(loss_train, label="Train Loss")
    plt.plot(loss_val, label="Validation Loss", linestyle="--")
    plt.title(f"Loss Curve – Task {task_id}")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy")
    plt.legend()
    plt.show()

    cm = confusion_matrix(y_val, y_val_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix – Task {task_id}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

    return model, scaler, {
        "epochs_used": len(f1_train),
        "f1_train": f1_train,
        "f1_val": f1_val,
        "loss_train": loss_train,
        "loss_val": loss_val,
        "confusion_matrix": cm
    }

# =========================
# Main
# =========================
if __name__ == "__main__":

    df = load_dataset("Project C - Dataset.csv")

    results = run_all_methods_per_task(
        df,
        target="Quality_Suit",
        corr_threshold=0.90,
        pca_components=4,
        top_k=10,
        std_alpha=0.05
    )

    for task_id in [1,2,3,4,5]:
   #      kfold_validation_per_task(
   #     df,
   #     task_id,
   #     results,
   #     k_values=[3,5,7,10],
   #     metric="f1"   # o "loss"
   # )
        train_final_model_per_task(df, task_id, results)
