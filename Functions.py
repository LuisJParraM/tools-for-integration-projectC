import re
import numpy as np
import pandas as pd

from scipy.stats import shapiro, ttest_ind, mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

# =========================
# 1) Load database
# =========================

def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep= ";")
    df.columns = df.columns.str.strip()
    return df

def get_task_columns(df, task_id):
    prefix = f"Task{task_id}_"
    return [
        c for c in df.columns
        if c.startswith(prefix)
        and pd.api.types.is_numeric_dtype(df[c])
    ]

def encode_binary_target(df: pd.DataFrame, target: str) -> pd.Series:
    y_raw = df[target]
    if pd.api.types.is_numeric_dtype(y_raw):
        return y_raw.astype(int)
    y_clean = y_raw.astype(str).str.strip().str.lower()
    mapping = {"real": 0, "vr": 1}
    y = y_clean.map(mapping)
    return y.astype(int)

def make_task_frame(df: pd.DataFrame, task_id: int, target: str) -> tuple[pd.DataFrame, pd.Series]:
    X_cols = get_task_columns(df, task_id)
    X = df[X_cols].copy()
    y = encode_binary_target(df, target)
    return X, y

def build_df_with_base_and_features(
    df: pd.DataFrame,
    results: dict,
    n_base_cols: int = 6
) -> pd.DataFrame:
    # 1) Base columns by position
    base_df = df.iloc[:, :n_base_cols].copy()
    # 2) Collect selected features
    selected_features = []
    for t, res in results.items():
        feats = res.get("final_selected_features", [])
        for f in feats:
            if f not in selected_features:
                selected_features.append(f)
    # 3) Feature dataframe
    feat_df = df[selected_features].copy()
    # 4) Concatenate
    df_final = pd.concat([base_df, feat_df], axis=1)

    return df_final

# =========================
# 2) Method A: Correlation filtering (X-X redundancy)
# =========================

def correlation_pairs(
    X: pd.DataFrame,
    threshold: float = 0.90,
    method: str = "pearson"
) -> pd.DataFrame:
    """
    Identifies highly correlated feature pairs.

    Returns a DataFrame with:
      - feature_1
      - feature_2
      - correlation

    No feature is removed automatically.
    """
    corr = X.corr(method=method)

    pairs = []
    cols = corr.columns

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            cval = corr.iloc[i, j]
            if abs(cval) >= threshold:
                pairs.append({
                    "feature_1": cols[i],
                    "feature_2": cols[j],
                    "correlation": cval
                })

    pairs_df = pd.DataFrame(pairs).sort_values(
        by="correlation", key=lambda s: s.abs(), ascending=False
    )

    return pairs_df

def select_top_4_features_per_task(df: pd.DataFrame, tasks: list = [1,2,3,4,5]) -> dict:
    top_features_dict = {}
    
    for t in tasks:
        # Selecciona columnas de la tarea t
        task_cols = [c for c in df.columns if c.startswith(f"Task{t}_")]
        X_task = df[task_cols]
        
        # PCA top features
        pca_top = pca_top_features_plot(X_task, n_components=4, top_k=35)
        
        # Correlaciones para eliminar redundancias
        corr_df = correlation_pairs(X_task[pca_top['feature']], threshold=0.9)
        features_to_remove = set()
        for _, row in corr_df.iterrows():
            # Eliminamos la segunda feature en el par correlacionado
            features_to_remove.add(row['feature_2'])
        
        filtered_features = [f for f in pca_top['feature'] if f not in features_to_remove]
        
        # Tomamos las top 4 finales
        top_features_dict[f"Task{t}"] = filtered_features[:4]
    
    return top_features_dict

# =========================
# 3) Method B: PCA (>=4 PCs)
# =========================

def pca_top_features_plot(
    X: pd.DataFrame,
    n_components: int = 4,
    top_k: int = 15,
    task_id: int | None = None
) -> pd.DataFrame:
    """
    PCA on X (standardized) and ranks features by:
      score(feature) = sum(|loading| * explained_variance_ratio) across the first PCs.
    Prints and plots Top-K features. Returns the Top-K DataFrame.
    """
    if X.shape[1] < 2:
        print("Not enough features for PCA.")
        return pd.DataFrame(columns=["feature", "feature_score"])
    n_components = min(n_components, X.shape[1])
    X_scaled = StandardScaler().fit_transform(X.fillna(0).values)
    pca = PCA(n_components=n_components).fit(X_scaled)
    loadings = pca.components_.T
    evr = pca.explained_variance_ratio_
    feat_scores = np.abs(loadings) @ evr
    top = (
        pd.DataFrame({"feature": X.columns, "feature_score": feat_scores})
        .sort_values("feature_score", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    return top

# =========================
# 4) Method C: Random Forest feature importance (top 10)
# =========================

def rf_top_features(
    X: pd.DataFrame,
    y: pd.Series,
    top_k: int = 10,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Fits a RandomForestClassifier and returns top-k features by impurity-based importance.
    Output columns: feature, importance
    """
    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
        min_samples_leaf=2,
        min_samples_split=4
    )
    rf.fit(X.values, y.values)

    importances = rf.feature_importances_
    imp = pd.DataFrame({"feature": X.columns, "importance": importances})
    imp = imp.sort_values("importance", ascending=False).head(top_k).reset_index(drop=True)
    return imp

# =========================
# 5) Method D: Std-only ranking (top 10 among *_standard_deviation)
# =========================

def joint_name_from_col(col: str) -> str:
    col2 = re.sub(r"^Task\d+_", "", col)
    return col2.replace("_standard_deviation", "")

def cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(float); y = y.astype(float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sx, sy = np.var(x, ddof=1), np.var(y, ddof=1)
    sp = np.sqrt(((nx - 1) * sx + (ny - 1) * sy) / (nx + ny - 2))
    if sp == 0:
        return np.nan
    return (np.mean(x) - np.mean(y)) / sp

def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(float); y = y.astype(float)
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    gt = sum(np.sum(xi > y) for xi in x)
    lt = sum(np.sum(xi < y) for xi in x)
    return (gt - lt) / (nx * ny)

def shapiro_p(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return np.nan
    try:
        return float(shapiro(x).pvalue)
    except Exception:
        return np.nan

def choose_and_run_test(x0: np.ndarray, x1: np.ndarray, alpha: float = 0.05) -> dict:
    x0 = x0[~np.isnan(x0)]
    x1 = x1[~np.isnan(x1)]

    p0 = shapiro_p(x0)
    p1 = shapiro_p(x1)

    normal0 = (not np.isnan(p0)) and (p0 > alpha)
    normal1 = (not np.isnan(p1)) and (p1 > alpha)

    if len(x0) < 2 or len(x1) < 2:
        return {"test": "insufficient_samples", "p": np.nan, "effect": None, "effect_value": np.nan}

    if normal0 and normal1:
        _, pval = ttest_ind(x0, x1, equal_var=False, nan_policy="omit")
        return {"test": "welch_ttest", "p": float(pval), "effect": "cohen_d", "effect_value": float(cohen_d(x0, x1))}
    else:
        _, pval = mannwhitneyu(x0, x1, alternative="two-sided")
        return {"test": "mannwhitney_u", "p": float(pval), "effect": "cliffs_delta", "effect_value": float(cliffs_delta(x0, x1))}

def std_significance_tests(
    X: pd.DataFrame,
    y: pd.Series,
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    STD method:
      - takes only columns containing 'standard_deviation'
      - splits values by y==0 vs y==1
      - Shapiro normality per group
      - Welch t-test if normal, else Mann-Whitney U
    Returns a DataFrame with p-values and effect sizes.
    """
    std_cols = [c for c in X.columns if "standard_deviation" in c]
    if len(std_cols) == 0:
        return pd.DataFrame()

    yv = y.astype(int).values

    rows = []
    for col in std_cols:
        x = X[col].astype(float).values
        x0 = x[yv == 0]
        x1 = x[yv == 1]

        res = choose_and_run_test(x0, x1, alpha=alpha)

        mean0 = np.nanmean(x0) if np.any(~np.isnan(x0)) else np.nan
        mean1 = np.nanmean(x1) if np.any(~np.isnan(x1)) else np.nan
        direction = (
            "group0>group1" if mean0 > mean1 else
            "group1>group0" if mean1 > mean0 else
            "equal"
        )

        rows.append({
            "joint": joint_name_from_col(col),
            "feature": col,
            "p_value": res["p"],
            "significant": (not np.isnan(res["p"])) and (res["p"] <= alpha),
            "test": res["test"],
            "effect": res["effect"] if res["effect"] else "-",
            "effect_value": res["effect_value"],
            "mean0": mean0,
            "mean1": mean1,
            "direction": direction
        })

    out = pd.DataFrame(rows).sort_values("p_value", ascending=True).reset_index(drop=True)
    return out

# =========================
# 6) Apply all methods per task
# =========================

def feature_to_joint_base(feature: str) -> str:
    """
    Maps a full feature name to a joint key (removes TaskX_ and the stat suffix).
    Examples:
      Task1_Hips_moy -> Hips
      Task1_Neck_median -> Neck
      Task1_Left_lower_arm_standard_deviation -> Left_lower_arm
      Task1_Right_arm_flexion_moy -> Right_arm_flexion
    """
    f = re.sub(r"^Task\d+_", "", feature)

    # handle standard_deviation suffix (2 tokens)
    if f.endswith("_standard_deviation"):
        return f.replace("_standard_deviation", "")

    # remove last token (min/max/moy/median/...)
    parts = f.split("_")
    return "_".join(parts[:-1]) if len(parts) > 1 else f

def resolve_redundancy_by_support(
    candidates: list[str],
    corr_pairs: pd.DataFrame,
    supported: set[str],
    threshold: float
) -> list[str]:
    """
    Removes redundancy at the END using correlation pairs.
    If two candidate features are highly correlated:
      - keep the one that appears in supported (PCA top or RF top)
      - if tie, keep the first (deterministic)
    """
    if corr_pairs.empty:
        return candidates

    keep = set(candidates)

    for _, r in corr_pairs.iterrows():
        f1, f2 = r["feature_1"], r["feature_2"]
        if abs(r["correlation"]) < threshold:
            continue

        if f1 in keep and f2 in keep:
            f1_sup = f1 in supported
            f2_sup = f2 in supported

            if f1_sup and not f2_sup:
                keep.discard(f2)
            elif f2_sup and not f1_sup:
                keep.discard(f1)
            else:
                keep.discard(f2)  # tie-break

    return [f for f in candidates if f in keep]

# =========================
# 6) Apply all methods per task
# =========================

def run_all_methods_per_task(
    df: pd.DataFrame,
    tasks: list[int] = [1, 2, 3, 4, 5],
    target: str = "Quality_Suit",
    corr_threshold: float = 0.95,
    pca_components: int = 4,
    top_k: int = 10,
    std_alpha: float = 0.05
) -> dict:
    """
    Methodology per task:
      1) STD -> filter significant joints
      2) PCA + RF -> importance (support)
      3) Correlation -> remove redundancy at the end
      4) Final selected features -> supported + significant joint + de-redundant
    """
    results = {}

    for t in tasks:
        X, y = make_task_frame(df, t, target=target)

        # A) Correlation pairs (X-X redundancy) -- used at the END only
        corr_pairs_df = correlation_pairs(X, threshold=corr_threshold)

        # B) PCA top features (target-free)
        pca_top = pca_top_features_plot(
            X,
            n_components=pca_components,
            top_k=top_k,
            task_id=t
        ) if X.shape[1] >= 2 else pd.DataFrame(columns=["feature", "feature_score"])

        # C) RF top features (needs target)
        rf_top = rf_top_features(X, y, top_k=top_k) if X.shape[1] >= 2 else pd.DataFrame(columns=["feature", "importance"])

        # D) STD significance tests (only std columns, needs target)
        std_all = std_significance_tests(X, y, alpha=std_alpha)
        std_sig = std_all[std_all["significant"]].copy() if not std_all.empty else pd.DataFrame()

        # =========================
        # FINAL SELECTION (your methodology)
        # STD -> PCA/RF -> correlation cleanup
        # =========================

        # 1) significant joints from STD
        sig_joint_set = set(std_sig["joint"].dropna().unique().tolist()) if not std_sig.empty else set()

        # 2) supported features from PCA + RF
        supported = set()
        if not pca_top.empty:
            supported |= set(pca_top["feature"].tolist())
        if not rf_top.empty:
            supported |= set(rf_top["feature"].tolist())

        # 3) keep only supported features whose joint is significant
        candidates = []
        for feat in supported:
            jb = feature_to_joint_base(feat)
            if jb in sig_joint_set:
                candidates.append(feat)

        # deterministic order: PCA order first, then RF, then remaining
        ordered = []
        if not pca_top.empty:
            ordered += [f for f in pca_top["feature"].tolist() if f in candidates]
        if not rf_top.empty:
            ordered += [f for f in rf_top["feature"].tolist() if f in candidates and f not in ordered]
        ordered += [f for f in candidates if f not in ordered]

        # 4) remove redundancy at the end using correlation pairs
        final_selected = resolve_redundancy_by_support(
            candidates=ordered,
            corr_pairs=corr_pairs_df,
            supported=supported,
            threshold=corr_threshold
        )

        results[t] = {
            "task": t,
            "target": target,
            "X_cols_original": list(X.columns),

            "corr_pairs": corr_pairs_df,
            "pca_top": pca_top,
            "rf_top": rf_top,
            "std_all": std_all,
            "std_significant": std_sig,

            # new outputs
            "std_significant_joints": sorted(list(sig_joint_set)),
            "supported_features": sorted(list(supported)),
            "final_candidates": ordered,
            "final_selected_features": final_selected
        }

    return results

def build_final_feature_dataset(
    df: pd.DataFrame,
    results: dict
) -> pd.DataFrame:
    """
    Builds a single DataFrame containing ONLY the final selected features
    across ALL tasks.

    - One column set for all tasks combined
    - Same rows as original dataset
    - No duplicated features
    """

    # Collect all selected features from all tasks
    selected_features = set()

    for task_id, res in results.items():
        feats = res.get("final_selected_features", [])
        selected_features.update(feats)

    # Keep deterministic order (sorted by task then name)
    selected_features = sorted(selected_features)

    # Subset original DataFrame
    df_final = df[selected_features].copy()

    return df_final

# =========================
# Utilities for Model 3
# =========================

def select_top_4_features_per_task(df, tasks=[1,2,3,4,5], n_components=4):
    """
    Select top PCA-based posture variables per task
    Used as regression outputs (Model 3)
    """
    top_features_dict = {}

    for t in tasks:
        task_cols = [c for c in df.columns if c.startswith(f"Task{t}_")]
        X_task = df[task_cols].fillna(0)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_task)

        pca = PCA(n_components=n_components)
        pca.fit(X_scaled)

        loadings = np.abs(pca.components_).sum(axis=0)
        sorted_idx = np.argsort(loadings)[::-1]

        top_features = [task_cols[i] for i in sorted_idx[:n_components]]
        top_features_dict[f"Task{t}"] = top_features

    return top_features_dict

# =========================
# Minimal usage example
# =========================
# if __name__ == "__main__":

#     df = load_dataset("Project C - Dataset.csv")

#     results = run_all_methods_per_task(
#         df,
#         target="Quality_Suit",
#         corr_threshold=0.90,
#         pca_components=4,
#         top_k=10,
#         std_alpha=0.05
#     )

#     # -------- Quick console summary --------
#     for t in results:
#         print(f"\n=== TASK {t} ===")

#         # A) Correlation (full list, no head)
#         print("\nCorrelation pairs (|corr| >= threshold):")
#         if results[t]["corr_pairs"].empty:
#             print("No highly correlated pairs.")
#         else:
#             print(results[t]["corr_pairs"].to_string(index=False))
#             print("Corr pairs found:", len(results[t]["corr_pairs"]))

#         # B) PCA
#         print("\nPCA top features:")
#         if results[t]["pca_top"].empty:
#             print("No PCA results.")
#         else:
#             print(results[t]["pca_top"].to_string(index=False))

#         # C) Random Forest
#         print("\nRF top features:")
#         if results[t]["rf_top"].empty:
#             print("No RF results.")
#         else:
#             print(results[t]["rf_top"].to_string(index=False))

#         # D) STD significance
#         print("\nSTD significant joints:")
#         std_sig = results[t]["std_significant"]
#         if std_sig.empty:
#             print("No significant joints.")
#         else:
#             print(
#                 std_sig[["joint", "p_value", "test", "effect", "effect_value"]]
#                 .to_string(index=False)
#             )

#         # FINAL selection (what really matters)
#         print("\nFINAL selected features (STD → PCA/RF → correlation):")
#         final_feats = results[t]["final_selected_features"]
#         if not final_feats:
#             print("No final features selected.")
#         else:
#             for f in final_feats:
#                 print(" -", f)
