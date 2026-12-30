from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    make_blobs,
    make_circles,
    make_moons,
)
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from lightgbm import (
        LGBMClassifier,
        LGBMRegressor,
        LGBMRanker,
        early_stopping,
        record_evaluation,
    )
except ImportError as exc:
    raise RuntimeError("Install the API dependencies with: pip install -r requirements.txt") from exc

app = FastAPI(title="LightGBM Interactive Lab API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "https://lightgbm-viz.onrender.com",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class HyperParams(BaseModel):
    boosting_mode: Literal["gbdt", "dart", "rf", "goss"] = "gbdt"
    n_estimators: int = Field(default=100, ge=5, le=500)
    learning_rate: float = Field(default=0.08, gt=0.0, le=1.0)
    num_leaves: int = Field(default=15, ge=2, le=255)
    max_depth: int = Field(default=-1, ge=-1, le=20)
    min_data_in_leaf: int = Field(default=10, ge=1, le=200)
    min_sum_hessian_in_leaf: float = Field(default=1e-3, ge=0.0, le=100.0)
    min_gain_to_split: float = Field(default=0.0, ge=0.0, le=10.0)
    lambda_l1: float = Field(default=0.0, ge=0.0, le=100.0)
    lambda_l2: float = Field(default=0.0, ge=0.0, le=100.0)
    feature_fraction: float = Field(default=1.0, gt=0.05, le=1.0)
    bagging_fraction: float = Field(default=1.0, gt=0.05, le=1.0)
    bagging_freq: int = Field(default=0, ge=0, le=20)
    top_rate: float = Field(default=0.2, gt=0.0, lt=1.0)
    other_rate: float = Field(default=0.1, gt=0.0, lt=1.0)
    max_bin: int = Field(default=255, ge=3, le=255)
    drop_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    skip_drop: float = Field(default=0.5, ge=0.0, le=1.0)
    early_stopping_rounds: int = Field(default=0, ge=0, le=100)
    objective: str = "auto"
    seed: int = 42
    train_ratio: float = Field(default=0.65, ge=0.4, le=0.85)
    valid_ratio: float = Field(default=0.15, ge=0.05, le=0.35)


class TrainingRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=4, max_length=100_000)
    target: str
    features: list[str] = Field(min_length=1, max_length=200)
    task_type: Literal["classification", "regression", "ranking"] = "classification"
    group_column: str | None = None
    surface_features: list[str] = Field(default_factory=list, max_length=2)
    params: HyperParams = Field(default_factory=HyperParams)
    include_details: bool = True
    selected_row_index: int | None = None


class TuneRequest(BaseModel):
    base: TrainingRequest
    param_x: str = "num_leaves"
    values_x: list[float] = Field(default_factory=lambda: [7, 15, 31])
    param_y: str | None = "learning_rate"
    values_y: list[float] = Field(default_factory=lambda: [0.03, 0.08, 0.15])


# ---------------------------------------------------------------------------
# Built-in datasets (Chapter 07)
# ---------------------------------------------------------------------------


def _build_builtin_datasets() -> dict[str, dict[str, Any]]:
    rng = np.random.default_rng(42)

    # 1. Iris (Multiclass)
    iris = load_iris(as_frame=True)
    iris_df = iris.frame.copy()
    iris_df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species_id"]
    iris_df["species"] = iris_df["species_id"].map({0: "Setosa", 1: "Versicolor", 2: "Virginica"})
    iris_df = iris_df.drop(columns=["species_id"])
    # Inject 4 missing values for the missing-value cleaning demo
    iris_records = iris_df.to_dict(orient="records")

    # 2. Breast Cancer (Binary)
    bc = load_breast_cancer(as_frame=True)
    bc_cols = [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness",
        "mean compactness",
        "mean concavity",
        "worst radius",
    ]
    bc_df = bc.frame[bc_cols + ["target"]].copy()
    bc_df.columns = [c.replace(" ", "_") for c in bc_cols] + ["diagnosis"]
    bc_df["diagnosis"] = bc_df["diagnosis"].map({0: "Malignant", 1: "Benign"})

    # 3. Diabetes (Regression)
    diab = load_diabetes(as_frame=True)
    diab_df = diab.frame.copy()
    diab_df.columns = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6", "progression"]

    # 4. 2D Moons
    xm, ym = make_moons(n_samples=260, noise=0.22, random_state=42)
    moons_df = pd.DataFrame({"x1": np.round(xm[:, 0], 4), "x2": np.round(xm[:, 1], 4), "label": np.where(ym == 1, "Class B", "Class A")})

    # 5. 2D Circles
    xc, yc = make_circles(n_samples=260, noise=0.1, factor=0.5, random_state=42)
    circles_df = pd.DataFrame({"x1": np.round(xc[:, 0], 4), "x2": np.round(xc[:, 1], 4), "label": np.where(yc == 1, "Inner", "Outer")})

    # 6. 2D Blobs
    xb, yb = make_blobs(n_samples=240, centers=3, cluster_std=1.15, random_state=42)
    blobs_df = pd.DataFrame({"x1": np.round(xb[:, 0], 4), "x2": np.round(xb[:, 1], 4), "cluster": [f"Cluster {i}" for i in yb]})

    # 7. 1D Step / Noisy Regression
    x1d = np.sort(rng.uniform(0, 10, 160))
    y1d = np.where(x1d < 3.0, 2.0, np.where(x1d < 6.5, 7.5, 4.2)) + rng.normal(0, 0.55, 160)
    step_df = pd.DataFrame({"x": np.round(x1d, 4), "y": np.round(y1d, 4)})

    # 8. 3D Synthetic Clusters
    x3, y3 = make_blobs(n_samples=240, n_features=3, centers=3, cluster_std=1.2, random_state=42)
    c3_df = pd.DataFrame({"feat_x": np.round(x3[:, 0], 3), "feat_y": np.round(x3[:, 1], 3), "feat_z": np.round(x3[:, 2], 3), "group": [f"Group {i}" for i in y3]})

    # 9. Missing-Value Demo (Breast cancer subset + synthetic NaNs)
    miss_df = bc_df.iloc[:200].copy()
    for col_i, col in enumerate(["mean_radius", "mean_texture", "mean_area"]):
        mask = rng.random(len(miss_df)) < (0.08 + col_i * 0.03)
        miss_df.loc[mask, col] = np.nan

    # 10. Synthetic Grouped Ranking
    rank_rows = []
    for qid in range(1, 26):
        for _ in range(8):
            BM25 = float(np.round(rng.uniform(0, 10), 3))
            clicks = float(np.round(rng.uniform(0, 50), 1))
            freshness = float(np.round(rng.uniform(0, 1), 3))
            score = 0.45 * BM25 + 0.06 * clicks + 1.8 * freshness + float(rng.normal(0, 0.6))
            rel = int(np.clip(np.floor(score / 2.2), 0, 3))
            rank_rows.append({"query_id": qid, "bm25_score": BM25, "click_rate": clicks, "freshness": freshness, "relevance": rel})
    rank_df = pd.DataFrame(rank_rows)

    # 11. Medium-Level Customer Churn CSV (600 rows, 8 features + realistic missing values)
    n_churn = 600
    age = rng.integers(20, 68, size=n_churn).astype(float)
    tenure = rng.integers(1, 72, size=n_churn).astype(float)
    monthly = np.round(rng.uniform(25, 130, size=n_churn), 2)
    total_spend = np.round(tenure * monthly * rng.uniform(0.85, 1.15, size=n_churn), 2)
    tickets = rng.poisson(2.2, size=n_churn).astype(float)
    usage_hrs = np.round(np.clip(rng.normal(18, 7, size=n_churn), 1, 45), 1)
    satisfaction = np.round(np.clip(rng.normal(3.3, 1.0, size=n_churn), 1, 5), 2)
    late_payments = rng.poisson(0.9, size=n_churn).astype(float)
    logit = (
        -0.4
        + 0.025 * monthly
        - 0.045 * tenure
        + 0.42 * tickets
        - 0.75 * satisfaction
        + 0.48 * late_payments
        - 0.05 * usage_hrs
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn_label = np.where(rng.random(n_churn) < prob, "Yes", "No")
    churn_df = pd.DataFrame({
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_spend": total_spend,
        "support_tickets": tickets,
        "usage_hours": usage_hrs,
        "satisfaction_score": satisfaction,
        "late_payments": late_payments,
        "churn": churn_label,
    })
    for ci, col in enumerate(["tenure_months", "monthly_charges", "satisfaction_score", "usage_hours"]):
        m = rng.random(n_churn) < (0.05 + (ci % 2) * 0.03)
        churn_df.loc[m, col] = np.nan

    def _clean(df: pd.DataFrame) -> list[dict[str, Any]]:
        return df.replace({np.nan: None}).to_dict(orient="records")

    return {
        "customer_churn_medium": {
            "id": "customer_churn_medium",
            "name": "Customer Churn (Medium, 600 rows + Missing)",
            "description": "Medium-level realistic telecom churn CSV with 8 numeric features and ~6% missing values ready for imputation.",
            "task_type": "classification",
            "target": "churn",
            "features": [
                "age",
                "tenure_months",
                "monthly_charges",
                "total_spend",
                "support_tickets",
                "usage_hours",
                "satisfaction_score",
                "late_payments",
            ],
            "rows": _clean(churn_df),
        },
        "iris": {
            "id": "iris",
            "name": "Iris Flowers",
            "description": "Classic 3-class botanical benchmark (150 rows, 4 features).",
            "task_type": "classification",
            "target": "species",
            "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
            "rows": iris_records,
        },
        "breast_cancer": {
            "id": "breast_cancer",
            "name": "Breast Cancer (Binary)",
            "description": "Binary medical diagnosis benchmark for ROC, PR & threshold tuning.",
            "task_type": "classification",
            "target": "diagnosis",
            "features": [c.replace(" ", "_") for c in bc_cols],
            "rows": _clean(bc_df),
        },
        "diabetes": {
            "id": "diabetes",
            "name": "Diabetes (Regression)",
            "description": "Continuous disease progression target (442 rows, 10 features).",
            "task_type": "regression",
            "target": "progression",
            "features": ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"],
            "rows": _clean(diab_df),
        },
        "moons_2d": {
            "id": "moons_2d",
            "name": "2D Moons (Non-linear)",
            "description": "Two interleaving half-circles ideal for 2D decision boundaries.",
            "task_type": "classification",
            "target": "label",
            "features": ["x1", "x2"],
            "rows": _clean(moons_df),
        },
        "circles_2d": {
            "id": "circles_2d",
            "name": "2D Circles (Concentric)",
            "description": "Concentric rings showcasing axis-aligned tree boundary steps.",
            "task_type": "classification",
            "target": "label",
            "features": ["x1", "x2"],
            "rows": _clean(circles_df),
        },
        "blobs_2d": {
            "id": "blobs_2d",
            "name": "2D Gaussian Blobs",
            "description": "Three separable 2D clusters for multi-class probability maps.",
            "task_type": "classification",
            "target": "cluster",
            "features": ["x1", "x2"],
            "rows": _clean(blobs_df),
        },
        "step_1d": {
            "id": "step_1d",
            "name": "1D Step Regression",
            "description": "Noisy 1D step function ideal for 1D split thresholds & residual animations.",
            "task_type": "regression",
            "target": "y",
            "features": ["x"],
            "rows": _clean(step_df),
        },
        "clusters_3d": {
            "id": "clusters_3d",
            "name": "3D Synthetic Clusters",
            "description": "Three Gaussian blobs in 3D space for 3D scatter & slicing.",
            "task_type": "classification",
            "target": "group",
            "features": ["feat_x", "feat_y", "feat_z"],
            "rows": _clean(c3_df),
        },
        "missing_demo": {
            "id": "missing_demo",
            "name": "Missing Values Demo",
            "description": "Tabular binary dataset with intentional NaNs to test native missing routing.",
            "task_type": "classification",
            "target": "diagnosis",
            "features": [c.replace(" ", "_") for c in bc_cols],
            "rows": _clean(miss_df),
        },
        "ranking_synth": {
            "id": "ranking_synth",
            "name": "Synthetic Ranking (LambdaRank)",
            "description": "25 query groups × 8 documents for NDCG@k learning-to-rank.",
            "task_type": "ranking",
            "target": "relevance",
            "group_column": "query_id",
            "features": ["bm25_score", "click_rate", "freshness"],
            "rows": _clean(rank_df),
        },
    }


BUILTIN_DATASETS = _build_builtin_datasets()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def serialize_tree(node: dict[str, Any], feature_names: list[str], depth: int = 0) -> dict[str, Any]:
    if "split_index" not in node:
        return {
            "leaf": True,
            "value": safe_float(node.get("leaf_value", 0)),
            "samples": int(node.get("leaf_count", 0)),
            "depth": depth,
        }
    feature_index = int(node["split_feature"])
    fname = feature_names[feature_index] if 0 <= feature_index < len(feature_names) else f"f{feature_index}"
    return {
        "leaf": False,
        "feature": fname,
        "threshold": safe_float(node.get("threshold", 0)),
        "gain": safe_float(node.get("split_gain", 0)),
        "samples": int(node.get("internal_count", 0)),
        "default_left": bool(node.get("default_left", True)),
        "missing_type": str(node.get("missing_type", "None")),
        "depth": depth,
        "left": serialize_tree(node["left_child"], feature_names, depth + 1),
        "right": serialize_tree(node["right_child"], feature_names, depth + 1),
    }


def _tree_stats(node: dict[str, Any]) -> tuple[int, int]:
    if node.get("leaf"):
        return 1, int(node.get("depth", 0))
    l_leaves, l_depth = _tree_stats(node["left"])
    r_leaves, r_depth = _tree_stats(node["right"])
    return l_leaves + r_leaves, max(l_depth, r_depth)


def _dcg(relevances: np.ndarray, k: int) -> float:
    r = relevances[:k]
    if len(r) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(r) + 2))
    return float(np.sum((np.power(2.0, r) - 1.0) / discounts))


def _ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, groups: np.ndarray, k: int) -> float:
    scores = []
    offset = 0
    for g in groups:
        g = int(g)
        yt = y_true[offset : offset + g]
        ys = y_score[offset : offset + g]
        offset += g
        order = np.argsort(-ys)
        ideal = np.sort(yt)[::-1]
        idcg = _dcg(ideal, k)
        if idcg > 0:
            scores.append(_dcg(yt[order], k) / idcg)
    return float(np.mean(scores)) if scores else 0.0


def _build_estimator_kwargs(p: HyperParams, n_train: int, task_type: str, n_classes: int) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    kwargs: dict[str, Any] = {
        "n_estimators": p.n_estimators,
        "learning_rate": p.learning_rate,
        "num_leaves": p.num_leaves,
        "max_depth": p.max_depth,
        "min_child_samples": max(1, min(p.min_data_in_leaf, max(1, n_train // 2))),
        "min_child_weight": p.min_sum_hessian_in_leaf,
        "min_split_gain": p.min_gain_to_split,
        "reg_alpha": p.lambda_l1,
        "reg_lambda": p.lambda_l2,
        "colsample_bytree": p.feature_fraction,
        "max_bin": p.max_bin,
        "random_state": p.seed,
        "verbosity": -1,
        "n_jobs": -1,
    }

    if p.max_depth > 0 and p.num_leaves > (2 ** p.max_depth):
        warnings.append(f"num_leaves ({p.num_leaves}) exceeds 2^max_depth ({2 ** p.max_depth}); LightGBM caps effective leaves by depth.")

    if p.boosting_mode == "goss":
        kwargs["boosting_type"] = "gbdt"
        kwargs["data_sample_strategy"] = "goss"
        top_r = p.top_rate
        other_r = min(p.other_rate, max(0.01, 0.99 - top_r))
        if p.top_rate + p.other_rate >= 1.0:
            warnings.append("GOSS requires top_rate + other_rate < 1.0; other_rate was clamped.")
        kwargs["top_rate"] = top_r
        kwargs["other_rate"] = other_r
        kwargs["subsample"] = 1.0
        kwargs["subsample_freq"] = 0
    elif p.boosting_mode == "rf":
        kwargs["boosting_type"] = "rf"
        sub = p.bagging_fraction if p.bagging_fraction < 1.0 else 0.8
        freq = p.bagging_freq if p.bagging_freq > 0 else 1
        if p.bagging_fraction >= 1.0 or p.bagging_freq == 0:
            warnings.append("RF requires bagging_fraction < 1 and bagging_freq > 0; auto-set to 0.8 / 1.")
        kwargs["subsample"] = sub
        kwargs["subsample_freq"] = freq
        kwargs["colsample_bytree"] = p.feature_fraction if p.feature_fraction < 1.0 else 0.8
    elif p.boosting_mode == "dart":
        kwargs["boosting_type"] = "dart"
        kwargs["drop_rate"] = p.drop_rate
        kwargs["skip_drop"] = p.skip_drop
        kwargs["subsample"] = p.bagging_fraction
        kwargs["subsample_freq"] = p.bagging_freq if p.bagging_fraction < 1.0 else 0
    else:
        kwargs["boosting_type"] = "gbdt"
        kwargs["subsample"] = p.bagging_fraction
        kwargs["subsample_freq"] = p.bagging_freq if p.bagging_fraction < 1.0 else 0

    if task_type == "regression" and p.objective in {"regression", "huber", "quantile"}:
        kwargs["objective"] = p.objective
    elif task_type == "classification":
        kwargs["objective"] = "binary" if n_classes == 2 else "multiclass"
        if n_classes > 2:
            kwargs["num_class"] = n_classes

    return kwargs, warnings


def _compute_score(result: dict[str, Any], task_type: str) -> float:
    if task_type == "classification":
        return safe_float(result.get("accuracy"), 0.0)
    if task_type == "ranking":
        return safe_float(result.get("ndcg_5"), 0.0)
    return safe_float(result.get("r2"), 0.0)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    import lightgbm as lgb

    return {"status": "ok", "engine": "LightGBM", "version": lgb.__version__}


@app.get("/api/datasets")
def list_datasets() -> dict[str, Any]:
    return {
        "datasets": [
            {
                "id": d["id"],
                "name": d["name"],
                "description": d["description"],
                "task_type": d["task_type"],
                "target": d["target"],
                "group_column": d.get("group_column"),
                "features": d["features"],
                "row_count": len(d["rows"]),
            }
            for d in BUILTIN_DATASETS.values()
        ]
    }


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str) -> dict[str, Any]:
    if dataset_id not in BUILTIN_DATASETS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset: {dataset_id}")
    return BUILTIN_DATASETS[dataset_id]


@app.post("/api/train")
def train(request: TrainingRequest) -> dict[str, Any]:
    frame = pd.DataFrame(request.rows)
    frame["_row_index"] = np.arange(len(frame))
    if request.target not in frame.columns:
        raise HTTPException(status_code=422, detail="The selected target column is missing.")

    features = [c for c in request.features if c in frame.columns and c != request.target]
    if request.group_column and request.group_column in features:
        features = [c for c in features if c != request.group_column]
    if not features:
        raise HTTPException(status_code=422, detail="Select at least one numeric feature other than the target.")

    for col in features:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    # Preserve missing values in features (LightGBM handles NaN natively!) — drop only missing targets
    frame = frame.dropna(subset=[request.target])
    if len(frame) < 4:
        raise HTTPException(status_code=422, detail="At least four rows with valid target values are required.")

    p = request.params
    x_values = frame[features].astype(float)
    row_indices = frame["_row_index"].astype(int).tolist()

    # ------------------------------------------------------------------
    # RANKING BRANCH
    # ------------------------------------------------------------------
    if request.task_type == "ranking":
        if not request.group_column or request.group_column not in frame.columns:
            raise HTTPException(status_code=422, detail="Ranking requires a valid query group column.")
        y_values = pd.to_numeric(frame[request.target], errors="coerce").fillna(0).astype(int)
        groups_col = frame[request.group_column]
        unique_groups = list(groups_col.unique())
        if len(unique_groups) < 3:
            raise HTTPException(status_code=422, detail="Ranking needs at least 3 distinct query groups.")
        rng = np.random.default_rng(p.seed)
        perm_groups = rng.permutation(unique_groups)
        n_tr_g = max(1, int(len(perm_groups) * p.train_ratio))
        n_va_g = max(1, int(len(perm_groups) * p.valid_ratio))
        if n_tr_g + n_va_g >= len(perm_groups):
            n_va_g = 1
            n_tr_g = len(perm_groups) - 2
        tr_g = set(perm_groups[:n_tr_g])
        va_g = set(perm_groups[n_tr_g : n_tr_g + n_va_g])
        te_g = set(perm_groups[n_tr_g + n_va_g :])

        def _slice_rank(gset: set[Any]):
            sub = frame[groups_col.isin(gset)].sort_values(request.group_column)
            g_sizes = sub.groupby(request.group_column, sort=False).size().tolist()
            return sub[features].astype(float), pd.to_numeric(sub[request.target], errors="coerce").fillna(0).astype(int), np.array(g_sizes), sub["_row_index"].astype(int).tolist()

        x_train, y_train, g_train, _ = _slice_rank(tr_g)
        x_valid, y_valid, g_valid, _ = _slice_rank(va_g)
        x_test, y_test, g_test, te_idx = _slice_rank(te_g)

        kwargs, warnings = _build_estimator_kwargs(p, len(x_train), "ranking", 0)
        history: dict[str, dict[str, list[float]]] = {}
        callbacks = [record_evaluation(history)]
        if p.early_stopping_rounds > 0 and p.boosting_mode != "dart":
            callbacks.append(early_stopping(p.early_stopping_rounds, verbose=False))
        estimator = LGBMRanker(**kwargs)
        started = time.perf_counter()
        estimator.fit(
            x_train,
            y_train,
            group=g_train,
            eval_X=(x_train, x_valid),
            eval_y=(y_train, y_valid),
            eval_group=[g_train, g_valid],
            eval_names=["train", "valid"],
            eval_at=[1, 3, 5],
            callbacks=callbacks,
        )
        elapsed = time.perf_counter() - started
        test_scores = estimator.predict(x_test)
        all_scores = estimator.predict(x_values)
        ndcg_by_k = [{"k": k, "ndcg": _ndcg_at_k(y_test.to_numpy(), test_scores, g_test, k)} for k in [1, 3, 5, 8]]
        # Per-query document ordering (Ch. 10 #41)
        ranking_queries = []
        offset = 0
        test_frame_sub = frame[groups_col.isin(te_g)].sort_values(request.group_column)
        for q_idx, g_size in enumerate(g_test[:8]):
            g_size = int(g_size)
            q_sub = test_frame_sub.iloc[offset : offset + g_size]
            q_ys = test_scores[offset : offset + g_size]
            q_yt = y_test.to_numpy()[offset : offset + g_size]
            offset += g_size
            order = np.argsort(-q_ys)
            ranking_queries.append({
                "query_id": str(q_sub[request.group_column].iloc[0]) if len(q_sub) else str(q_idx + 1),
                "docs": [
                    {
                        "rank": r_i + 1,
                        "relevance": int(q_yt[idx]),
                        "score": safe_float(q_ys[idx]),
                    }
                    for r_i, idx in enumerate(order)
                ],
            })
        metric_key = next(iter(history.get("train", {})), None)
        tr_curve = history.get("train", {}).get(metric_key, [])
        va_curve = history.get("valid", {}).get(metric_key, [])
        tree_info = estimator.booster_.dump_model()["tree_info"]
        trees = [serialize_tree(t["tree_structure"], features) for t in tree_info[:8]]
        return {
            "task_type": "ranking",
            "boosting_mode": p.boosting_mode,
            "warnings": warnings,
            "training_time": elapsed,
            "trees": int(estimator.booster_.current_iteration()),
            "best_iteration": int(getattr(estimator, "best_iteration_", 0) or estimator.booster_.current_iteration()),
            "samples": int(len(frame)),
            "train_samples": int(len(x_train)),
            "valid_samples": int(len(x_valid)),
            "test_samples": int(len(x_test)),
            "ndcg_1": ndcg_by_k[0]["ndcg"],
            "ndcg_3": ndcg_by_k[1]["ndcg"],
            "ndcg_5": ndcg_by_k[2]["ndcg"],
            "ndcg_by_k": ndcg_by_k,
            "ranking_queries": ranking_queries,
            "metric_name": metric_key or "ndcg@1",
            "history": [{"iteration": i + 1, "train": safe_float(tr_curve[i]), "valid": safe_float(va_curve[i])} for i in range(min(len(tr_curve), len(va_curve)))],
            "feature_importance_gain": [{"feature": f, "value": safe_float(v)} for f, v in sorted(zip(features, estimator.booster_.feature_importance(importance_type="gain")), key=lambda x: x[1], reverse=True)],
            "feature_importance_split": [{"feature": f, "value": safe_float(v)} for f, v in sorted(zip(features, estimator.booster_.feature_importance(importance_type="split")), key=lambda x: x[1], reverse=True)],
            "predictions": [{"row_index": ri, "prediction": safe_float(sc)} for ri, sc in zip(row_indices, all_scores)],
            "tree": trees[0] if trees else None,
            "trees_list": trees,
            "tree_complexity": [{"tree": i + 1, "leaves": _tree_stats(t)[0], "depth": _tree_stats(t)[1]} for i, t in enumerate(trees)],
            "features": features,
            "effective_params": kwargs,
        }

    # ------------------------------------------------------------------
    # CLASSIFICATION & REGRESSION
    # ------------------------------------------------------------------
    if request.task_type == "classification":
        encoder = LabelEncoder()
        y_values = pd.Series(encoder.fit_transform(frame[request.target].astype(str)), index=frame.index)
        class_counts = y_values.value_counts()
        if len(class_counts) < 2:
            raise HTTPException(status_code=422, detail="Classification requires at least two target classes.")
        if class_counts.min() < 3:
            raise HTTPException(status_code=422, detail="Each class needs at least 3 rows for train/valid/test splits.")
        stratify_all = y_values
        class_names = [str(c) for c in encoder.classes_]
        n_classes = len(class_names)
    else:
        y_values = pd.to_numeric(frame[request.target], errors="coerce")
        valid_mask = y_values.notna()
        x_values = x_values.loc[valid_mask]
        y_values = y_values.loc[valid_mask]
        frame = frame.loc[valid_mask]
        row_indices = frame["_row_index"].astype(int).tolist()
        if len(y_values) < 6:
            raise HTTPException(status_code=422, detail="Regression requires at least 6 valid numeric target values.")
        stratify_all = None
        class_names = []
        n_classes = 0

    test_size = max(1.0 - p.train_ratio - p.valid_ratio, 0.15)
    test_count = max(int(np.ceil(len(x_values) * test_size)), n_classes if request.task_type == "classification" else 2)
    x_temp, x_test, y_temp, y_test = train_test_split(
        x_values, y_values, test_size=test_count, random_state=p.seed, stratify=stratify_all
    )
    rel_valid = p.valid_ratio / max(0.2, p.train_ratio + p.valid_ratio)
    val_count = max(int(np.ceil(len(x_temp) * rel_valid)), n_classes if request.task_type == "classification" else 2)
    if val_count >= len(x_temp) - (n_classes if request.task_type == "classification" else 2):
        val_count = max(n_classes if request.task_type == "classification" else 1, len(x_temp) // 5)
    stratify_temp = y_temp if request.task_type == "classification" and y_temp.value_counts().min() >= 2 else None
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_temp, y_temp, test_size=val_count, random_state=p.seed, stratify=stratify_temp
    )

    kwargs, warnings = _build_estimator_kwargs(p, len(x_train), request.task_type, n_classes)
    history = {}
    callbacks = [record_evaluation(history)]
    if p.early_stopping_rounds > 0:
        if p.boosting_mode == "dart":
            warnings.append("Early stopping is disabled in DART mode.")
        else:
            callbacks.append(early_stopping(p.early_stopping_rounds, verbose=False))

    if request.task_type == "classification":
        eval_metric = "binary_logloss" if n_classes == 2 else "multi_logloss"
        estimator = LGBMClassifier(**kwargs)
        fit_kw: dict[str, Any] = {"eval_metric": eval_metric}
    else:
        estimator = LGBMRegressor(**kwargs)
        fit_kw = {"eval_metric": "rmse"}

    started = time.perf_counter()
    estimator.fit(
        x_train,
        y_train,
        eval_X=(x_train, x_valid),
        eval_y=(y_train, y_valid),
        eval_names=["train", "valid"],
        callbacks=callbacks,
        **fit_kw,
    )
    elapsed = time.perf_counter() - started

    metric_key = next(iter(history.get("train", {})), None)
    tr_curve = history.get("train", {}).get(metric_key, [])
    va_curve = history.get("valid", {}).get(metric_key, [])
    best_iter = int(getattr(estimator, "best_iteration_", 0) or len(va_curve) or estimator.booster_.current_iteration())
    step = max(1, len(tr_curve) // 60)
    chart_history = [
        {"iteration": i + 1, "train": safe_float(tr_curve[i]), "valid": safe_float(va_curve[i])}
        for i in range(min(len(tr_curve), len(va_curve)))
        if i % step == 0 or i == len(tr_curve) - 1 or i == best_iter - 1
    ]

    result: dict[str, Any] = {
        "task_type": request.task_type,
        "boosting_mode": p.boosting_mode,
        "warnings": warnings,
        "training_time": elapsed,
        "trees": int(estimator.booster_.current_iteration()),
        "best_iteration": best_iter,
        "metric_name": metric_key or ("logloss" if request.task_type == "classification" else "rmse"),
        "history": chart_history,
        "features": features,
        "class_names": class_names,
        "samples": int(len(frame)),
        "train_samples": int(len(x_train)),
        "valid_samples": int(len(x_valid)),
        "test_samples": int(len(x_test)),
        "effective_params": kwargs,
        "feature_importance": [
            {"feature": f, "value": safe_float(v)}
            for f, v in sorted(zip(features, estimator.booster_.feature_importance(importance_type="gain")), key=lambda x: x[1], reverse=True)
        ],
        "feature_importance_split": [
            {"feature": f, "value": safe_float(v)}
            for f, v in sorted(zip(features, estimator.booster_.feature_importance(importance_type="split")), key=lambda x: x[1], reverse=True)
        ],
    }

    if request.task_type == "classification":
        y_pred_test = estimator.predict(x_test).astype(int)
        y_proba_test = estimator.predict_proba(x_test)
        y_pred_all = estimator.predict(x_values).astype(int)
        y_proba_all = estimator.predict_proba(x_values)
        predicted_labels = encoder.inverse_transform(y_pred_all)

        result["accuracy"] = safe_float(accuracy_score(y_test, y_pred_test))
        result["precision"] = safe_float(precision_score(y_test, y_pred_test, average="macro", zero_division=0))
        result["recall"] = safe_float(recall_score(y_test, y_pred_test, average="macro", zero_division=0))
        result["f1"] = safe_float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))
        result["log_loss"] = safe_float(log_loss(y_test, y_proba_test, labels=estimator.classes_))
        cm = confusion_matrix(y_test, y_pred_test, labels=np.arange(n_classes))
        result["confusion_matrix"] = cm.tolist()

        if n_classes == 2:
            pos_proba = y_proba_test[:, 1]
            fpr, tpr, _ = roc_curve(y_test, pos_proba)
            prec_c, rec_c, _ = precision_recall_curve(y_test, pos_proba)
            result["roc_auc"] = safe_float(roc_auc_score(y_test, pos_proba))
            result["pr_auc"] = safe_float(average_precision_score(y_test, pos_proba))
            result["brier"] = safe_float(brier_score_loss(y_test, pos_proba))
            # Calibration bins
            bins = np.linspace(0, 1, 11)
            cal_pts = []
            for bi in range(10):
                mask = (pos_proba >= bins[bi]) & (pos_proba <= bins[bi + 1] if bi == 9 else pos_proba < bins[bi + 1])
                if mask.sum() > 0:
                    cal_pts.append({"bin_mean": safe_float(pos_proba[mask].mean()), "true_frac": safe_float(y_test.to_numpy()[mask].mean()), "count": int(mask.sum())})
            result["calibration_curve"] = cal_pts
            result["test_probabilities"] = [{"y_true": int(yt), "prob": safe_float(pr)} for yt, pr in zip(y_test.to_numpy(), pos_proba)]
        else:
            # One-vs-rest macro curve
            y_bin = np.eye(n_classes)[y_test.to_numpy()]
            try:
                result["roc_auc"] = safe_float(roc_auc_score(y_bin, y_proba_test, multi_class="ovr", average="macro"))
            except Exception:
                result["roc_auc"] = 0.0
            result["pr_auc"] = safe_float(np.mean([average_precision_score(y_bin[:, c], y_proba_test[:, c]) for c in range(n_classes)]))
            # Use class 0 or argmax for preview curve
            fpr, tpr, _ = roc_curve(y_bin[:, 1], y_proba_test[:, 1])
            prec_c, rec_c, _ = precision_recall_curve(y_bin[:, 1], y_proba_test[:, 1])
            result["brier"] = safe_float(np.mean(np.sum((y_proba_test - y_bin) ** 2, axis=1)))
            pos_proba = y_proba_test[:, 1]
            bins = np.linspace(0, 1, 11)
            cal_pts = []
            for bi in range(10):
                mask = (pos_proba >= bins[bi]) & (pos_proba <= bins[bi + 1] if bi == 9 else pos_proba < bins[bi + 1])
                if mask.sum() > 0:
                    cal_pts.append({"bin_mean": safe_float(pos_proba[mask].mean()), "true_frac": safe_float(y_bin[:, 1][mask].mean()), "count": int(mask.sum())})
            result["calibration_curve"] = cal_pts
            result["test_probabilities"] = [{"y_true": int(yt), "prob": safe_float(pr)} for yt, pr in zip(y_bin[:, 1], pos_proba)]

        r_step = max(1, len(fpr) // 50)
        result["roc_curve"] = [{"fpr": safe_float(fpr[i]), "tpr": safe_float(tpr[i])} for i in range(0, len(fpr), r_step)] + [{"fpr": 1.0, "tpr": 1.0}]
        p_step = max(1, len(prec_c) // 50)
        result["pr_curve"] = [{"recall": safe_float(rec_c[i]), "precision": safe_float(prec_c[i])} for i in range(0, len(prec_c), p_step)]

        result["predictions"] = [
            {
                "row_index": ri,
                "actual": str(encoder.inverse_transform([int(y_values.iloc[i])])[0]),
                "prediction": str(predicted_labels[i]),
                "correct": bool(y_pred_all[i] == int(y_values.iloc[i])),
                "confidence": safe_float(y_proba_all[i].max()),
                "probs": [safe_float(v) for v in y_proba_all[i]],
            }
            for i, ri in enumerate(row_indices)
        ]
    else:
        y_pred_test = estimator.predict(x_test)
        y_pred_all = estimator.predict(x_values)
        resid_test = y_test.to_numpy() - y_pred_test
        mse_val = mean_squared_error(y_test, y_pred_test)
        result["mae"] = safe_float(mean_absolute_error(y_test, y_pred_test))
        result["mse"] = safe_float(mse_val)
        result["rmse"] = safe_float(mse_val ** 0.5)
        result["r2"] = safe_float(r2_score(y_test, y_pred_test))
        result["residuals"] = [
            {"actual": safe_float(yt), "predicted": safe_float(yp), "residual": safe_float(yt - yp)}
            for yt, yp in zip(y_test.to_numpy()[:200], y_pred_test[:200])
        ]
        # Residual histogram
        counts, edges = np.histogram(resid_test, bins=14)
        result["residual_hist"] = [
            {"bin": f"{edges[i]:.2f}", "count": int(counts[i]), "mid": safe_float((edges[i] + edges[i + 1]) / 2)}
            for i in range(len(counts))
        ]
        # Q-Q plot data (theoretical normal quantiles vs standardized residuals)
        if len(resid_test) >= 4:
            from scipy import stats as scipy_stats
            std_r = (resid_test - resid_test.mean()) / (resid_test.std() if resid_test.std() > 1e-12 else 1.0)
            sorted_r = np.sort(std_r)
            theo_q = scipy_stats.norm.ppf((np.arange(len(sorted_r)) + 0.5) / len(sorted_r))
            result["qq_plot"] = [
                {"theoretical": safe_float(t), "sample": safe_float(s)}
                for t, s in zip(theo_q, sorted_r)
            ]
        else:
            result["qq_plot"] = []
        result["predictions"] = [
            {
                "row_index": ri,
                "actual": safe_float(y_values.iloc[i]),
                "prediction": safe_float(y_pred_all[i]),
                "residual": safe_float(y_values.iloc[i] - y_pred_all[i]),
            }
            for i, ri in enumerate(row_indices)
        ]

    if not request.include_details:
        return result

    # ------------------------------------------------------------------
    # Trees & Complexity
    # ------------------------------------------------------------------
    tree_info = estimator.booster_.dump_model()["tree_info"]
    trees_list = [serialize_tree(t["tree_structure"], features) for t in tree_info[:12]]
    result["tree"] = trees_list[0] if trees_list else None
    result["trees_list"] = trees_list
    result["tree_complexity"] = [
        {"tree": i + 1, "leaves": _tree_stats(t)[0], "depth": _tree_stats(t)[1]}
        for i, t in enumerate(trees_list)
    ]

    # ------------------------------------------------------------------
    # Explainability: TreeSHAP, Waterfall, Permutation Importance, PDP/ICE
    # ------------------------------------------------------------------
    explain_positions = np.unique(np.linspace(0, len(x_values) - 1, min(len(x_values), 600), dtype=int))
    explain_rows = x_values.iloc[explain_positions]
    raw_contrib = np.asarray(estimator.booster_.predict(explain_rows, pred_contrib=True))

    if request.task_type == "classification":
        if n_classes == 2:
            cmat = raw_contrib.reshape(len(explain_rows), len(features) + 1)
            base_vals = cmat[:, -1]
            row_contrib = cmat[:, :-1]
            summary_vals = np.abs(row_contrib).mean(axis=0)
            shap_class = class_names[1]
        else:
            cmat = raw_contrib.reshape(len(explain_rows), n_classes, len(features) + 1)
            pred_c = estimator.predict(explain_rows).astype(int)
            row_contrib = cmat[np.arange(len(explain_rows)), pred_c, :-1]
            base_vals = cmat[np.arange(len(explain_rows)), pred_c, -1]
            summary_vals = np.abs(cmat[:, :, :-1]).mean(axis=(0, 1))
            shap_class = "predicted class"
    else:
        cmat = raw_contrib.reshape(len(explain_rows), len(features) + 1)
        base_vals = cmat[:, -1]
        row_contrib = cmat[:, :-1]
        summary_vals = np.abs(row_contrib).mean(axis=0)
        shap_class = request.target

    result["shap_class"] = shap_class
    result["shap_summary"] = [
        {"feature": f, "mean_abs_shap": safe_float(v)}
        for f, v in sorted(zip(features, summary_vals), key=lambda x: x[1], reverse=True)
    ]
    sample_pos = np.unique(np.linspace(0, len(explain_rows) - 1, min(len(explain_rows), 100), dtype=int))
    result["shap_samples"] = [
        {
            "row_index": row_indices[explain_positions[sp]],
            "base_value": safe_float(base_vals[sp]),
            "values": [
                {
                    "feature": f,
                    "feature_value": safe_float(explain_rows.iloc[sp][f], 0.0),
                    "shap_value": safe_float(row_contrib[sp, fi]),
                }
                for fi, f in enumerate(features)
            ],
        }
        for sp in sample_pos
    ]

    # Permutation importance on held-out test set
    try:
        scoring = "accuracy" if request.task_type == "classification" else "r2"
        pi = permutation_importance(estimator, x_test, y_test, n_repeats=5, random_state=p.seed, scoring=scoring)
        result["permutation_importance"] = [
            {"feature": f, "mean": safe_float(m), "std": safe_float(s)}
            for f, m, s in sorted(zip(features, pi.importances_mean, pi.importances_std), key=lambda x: x[1], reverse=True)
        ]
    except Exception:
        result["permutation_importance"] = []

    # PDP & ICE for top feature (or selected surface_features[0])
    pdp_feature = request.surface_features[0] if request.surface_features and request.surface_features[0] in features else result["feature_importance"][0]["feature"]
    col_vals = x_values[pdp_feature].dropna()
    if len(col_vals) >= 4:
        grid = np.linspace(float(col_vals.quantile(0.05)), float(col_vals.quantile(0.95)), 16)
        ice_idx = np.unique(np.linspace(0, len(x_values) - 1, min(14, len(x_values)), dtype=int))
        ice_base = x_values.iloc[ice_idx].copy()
        ice_curves: list[list[float]] = [[] for _ in range(len(ice_idx))]
        pdp_avg: list[float] = []
        for gv in grid:
            tmp = ice_base.copy()
            tmp[pdp_feature] = float(gv)
            preds = estimator.predict_proba(tmp)[:, min(1, n_classes - 1)] if request.task_type == "classification" else estimator.predict(tmp)
            pdp_avg.append(safe_float(np.mean(preds)))
            for j, pv in enumerate(preds):
                ice_curves[j].append(safe_float(pv))
        result["pdp_ice"] = {
            "feature": pdp_feature,
            "grid": [safe_float(g) for g in grid],
            "pdp": pdp_avg,
            "ice": ice_curves,
        }
    else:
        result["pdp_ice"] = None

    # ------------------------------------------------------------------
    # Geometry: 1D slice, 2D decision boundary / heatmap / contour, 3D surface, PCA 2D
    # ------------------------------------------------------------------
    sf = [f for f in request.surface_features if f in features][:2]
    if len(sf) < 2 and len(features) >= 2:
        sf = features[:2]

    # 1D curve (varies first feature, others held at median)
    f1 = sf[0] if sf else features[0]
    f1_vals = x_values[f1].dropna()
    if len(f1_vals) >= 2:
        g1 = np.linspace(float(f1_vals.min()), float(f1_vals.max()), 50)
        med = x_values.median()
        df1 = pd.DataFrame([{**med.to_dict(), f1: float(v)} for v in g1], columns=features)
        y1_curve = estimator.predict_proba(df1)[:, min(1, n_classes - 1)] if request.task_type == "classification" else estimator.predict(df1)
        pts_1d = []
        for i in range(min(len(x_values), 220)):
            actual_v = float(y_values.iloc[i]) if request.task_type == "regression" else (1.0 if int(y_values.iloc[i]) == min(1, n_classes - 1) else 0.0)
            pred_v = float(result["predictions"][i]["probs"][min(1, n_classes - 1)]) if request.task_type == "classification" else float(result["predictions"][i]["prediction"])
            pts_1d.append({"x": safe_float(x_values.iloc[i][f1]), "y": safe_float(actual_v), "pred": safe_float(pred_v), "resid": safe_float(actual_v - pred_v)})
        result["curve_1d"] = {
            "feature": f1,
            "x_values": [safe_float(v) for v in g1],
            "y_values": [safe_float(v) for v in y1_curve],
            "points": pts_1d,
            "label": f"P({class_names[min(1, n_classes - 1)]})" if request.task_type == "classification" else request.target,
        }
    else:
        result["curve_1d"] = None

    # 2D boundary/heatmap/contour & 3D surface
    if len(sf) == 2 and sf[0] != sf[1]:
        sx, sy = sf
        x_min, x_max = float(x_values[sx].quantile(0.02)), float(x_values[sx].quantile(0.98))
        y_min, y_max = float(x_values[sy].quantile(0.02)), float(x_values[sy].quantile(0.98))
        xg = np.linspace(x_min, x_max, 24)
        yg = np.linspace(y_min, y_max, 24)
        med = x_values.median()
        s_rows = pd.DataFrame([{**med.to_dict(), sx: float(xv), sy: float(yv)} for yv in yg for xv in xg], columns=features)
        if request.task_type == "classification":
            probs_grid = estimator.predict_proba(s_rows)
            cls_idx = min(1, n_classes - 1)
            zg = probs_grid[:, cls_idx]
            pred_cls_grid = np.argmax(probs_grid, axis=1).reshape(len(yg), len(xg)).tolist()
            z_label = f"P({class_names[cls_idx]})"
        else:
            zg = estimator.predict(s_rows)
            pred_cls_grid = None
            z_label = request.target

        result["surface"] = {
            "x_feature": sx,
            "y_feature": sy,
            "z_label": z_label,
            "x_values": [safe_float(v) for v in xg],
            "y_values": [safe_float(v) for v in yg],
            "z_values": np.asarray(zg).reshape(len(yg), len(xg)).tolist(),
            "class_grid": pred_cls_grid,
        }
    else:
        result["surface"] = None

    # PCA 2D projection for high-dimensional preview
    if len(features) >= 2:
        try:
            filled = x_values.fillna(x_values.median()).to_numpy()
            std = np.where(filled.std(axis=0) == 0, 1.0, filled.std(axis=0))
            normed = (filled - filled.mean(axis=0)) / std
            pca = PCA(n_components=2, random_state=42)
            proj = pca.fit_transform(normed)
            result["pca_2d"] = {
                "ev1": safe_float(pca.explained_variance_ratio_[0]),
                "ev2": safe_float(pca.explained_variance_ratio_[1]),
                "points": [
                    {
                        "x": safe_float(proj[i, 0]),
                        "y": safe_float(proj[i, 1]),
                        "label": str(result["predictions"][i].get("actual", result["predictions"][i].get("prediction"))),
                        "correct": bool(result["predictions"][i].get("correct", True)),
                    }
                    for i in range(min(len(proj), 260))
                ],
            }
        except Exception:
            result["pca_2d"] = None
    else:
        result["pca_2d"] = None

    # Correlation matrix (up to 10 numeric features)
    corr_cols = features[:10]
    corr_df = x_values[corr_cols].corr().fillna(0.0)
    result["correlation"] = {
        "features": corr_cols,
        "matrix": [[safe_float(v) for v in row] for row in corr_df.to_numpy().tolist()],
    }

    # Real Gradient & Hessian distributions on training set (Ch. 09 #24-25)
    try:
        if request.task_type == "classification":
            tr_probs = estimator.predict_proba(x_train)
            if n_classes == 2:
                g_arr = tr_probs[:, 1] - y_train.to_numpy()
                h_arr = tr_probs[:, 1] * (1.0 - tr_probs[:, 1])
            else:
                y_oh = np.eye(n_classes)[y_train.to_numpy()]
                g_arr = (tr_probs - y_oh).ravel()
                h_arr = (tr_probs * (1.0 - tr_probs)).ravel()
        else:
            tr_pred = estimator.predict(x_train)
            g_arr = tr_pred - y_train.to_numpy()
            h_arr = np.ones_like(g_arr)
        g_counts, g_edges = np.histogram(g_arr, bins=14)
        h_counts, h_edges = np.histogram(h_arr, bins=12)
        result["grad_hess_dist"] = {
            "gradients": [{"bin": f"{g_edges[i]:.2f}", "count": int(g_counts[i])} for i in range(len(g_counts))],
            "hessians": [{"bin": f"{h_edges[i]:.2f}", "count": int(h_counts[i])} for i in range(len(h_counts))],
        }
    except Exception:
        result["grad_hess_dist"] = None

    # Ensemble prediction evolution across boosting rounds for sample 0..2 (Ch. 09 #29-30)
    try:
        total_trees = int(estimator.booster_.current_iteration())
        sample_ev = x_values.iloc[:3]
        checkpoints = sorted(set(np.linspace(1, max(1, total_trees), min(12, max(1, total_trees)), dtype=int).tolist()))
        evo_rows = []
        for cp in checkpoints:
            raw_s = estimator.booster_.predict(sample_ev, raw_score=True, num_iteration=cp)
            entry = {"iteration": int(cp)}
            for s_i in range(len(sample_ev)):
                val = raw_s[s_i][0] if np.ndim(raw_s[s_i]) > 0 else raw_s[s_i]
                entry[f"row_{s_i}"] = safe_float(val)
            evo_rows.append(entry)
        result["ensemble_evolution"] = evo_rows
    except Exception:
        result["ensemble_evolution"] = []

    # Feature SHAP synergy / interaction proxy matrix (correlation of SHAP contributions across samples)
    try:
        shap_df = pd.DataFrame(row_contrib, columns=features).iloc[:, :8]
        s_corr = shap_df.corr().fillna(0.0).abs()
        result["shap_interactions"] = {
            "features": list(shap_df.columns),
            "matrix": [[safe_float(v) for v in row] for row in s_corr.to_numpy().tolist()],
        }
    except Exception:
        result["shap_interactions"] = None

    return result


@app.post("/api/compare")
def compare(request: TrainingRequest) -> dict[str, Any]:
    modes: list[Literal["gbdt", "dart", "rf", "goss"]] = ["gbdt", "dart", "rf", "goss"]
    results = []
    for mode in modes:
        mod_params = request.params.model_copy(update={"boosting_mode": mode})
        try:
            fitted = train(request.model_copy(update={"params": mod_params, "include_details": False}))
            results.append({
                "mode": mode,
                "label": mode.upper(),
                "accuracy": fitted.get("accuracy"),
                "f1": fitted.get("f1"),
                "roc_auc": fitted.get("roc_auc"),
                "log_loss": fitted.get("log_loss"),
                "r2": fitted.get("r2"),
                "rmse": fitted.get("rmse"),
                "ndcg_5": fitted.get("ndcg_5"),
                "training_time": fitted["training_time"],
                "trees": fitted["trees"],
                "warnings": fitted.get("warnings", []),
            })
        except HTTPException as exc:
            results.append({"mode": mode, "label": mode.upper(), "error": exc.detail, "training_time": 0, "trees": 0})
    valid_res = [r for r in results if "error" not in r]
    best = max(valid_res, key=lambda r: _compute_score(r, request.task_type)) if valid_res else None
    return {
        "models": results,
        "best_model": best["mode"] if best else None,
        "selection_metric": "accuracy" if request.task_type == "classification" else ("ndcg_5" if request.task_type == "ranking" else "r2"),
    }


@app.post("/api/tune")
def tune(request: TuneRequest) -> dict[str, Any]:
    grid_results = []
    vx = request.values_x[:6]
    vy = request.values_y[:6] if request.param_y else [None]
    int_params = {"num_leaves", "max_depth", "n_estimators", "min_data_in_leaf", "max_bin", "bagging_freq"}
    for xv in vx:
        for yv in vy:
            updates: dict[str, Any] = {request.param_x: int(round(xv)) if request.param_x in int_params else float(xv)}
            if request.param_y and yv is not None:
                updates[request.param_y] = int(round(yv)) if request.param_y in int_params else float(yv)
            try:
                mp = request.base.params.model_copy(update=updates)
                fitted = train(request.base.model_copy(update={"params": mp, "include_details": False}))
                score = _compute_score(fitted, request.base.task_type)
                grid_results.append({
                    "x": xv,
                    "y": yv,
                    "score": safe_float(score),
                    "training_time": safe_float(fitted["training_time"]),
                    "trees": int(fitted["trees"]),
                    "params": updates,
                })
            except Exception as exc:
                grid_results.append({"x": xv, "y": yv, "score": None, "error": str(exc), "params": updates})
    ok = [g for g in grid_results if g["score"] is not None]
    best = max(ok, key=lambda g: g["score"]) if ok else None
    return {
        "param_x": request.param_x,
        "param_y": request.param_y,
        "values_x": vx,
        "values_y": request.values_y[:6] if request.param_y else [],
        "metric": "accuracy" if request.base.task_type == "classification" else ("ndcg_5" if request.base.task_type == "ranking" else "r2"),
        "grid": grid_results,
        "best": best,
    }
