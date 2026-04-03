"""
auto_modeler.py
複数のMLアルゴリズムを交差検証で評価し、最良モデルを自動選択するAutoMLモジュール
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import get_scorer_names
from typing import Any

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


def _get_candidate_models(task_type: str) -> dict[str, Any]:
    """タスク種別に応じた候補モデル辞書を返す"""
    models = {}

    if task_type in ("binary", "multiclass"):
        models["RandomForest"] = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        models["GradientBoosting"] = GradientBoostingClassifier(n_estimators=200, random_state=42)
        models["LogisticRegression"] = LogisticRegression(max_iter=1000, random_state=42)
        if HAS_XGB:
            eval_metric = "logloss" if task_type == "binary" else "mlogloss"
            models["XGBoost"] = XGBClassifier(
                n_estimators=200, random_state=42, eval_metric=eval_metric,
                use_label_encoder=False, verbosity=0
            )
        if HAS_LGB:
            models["LightGBM"] = LGBMClassifier(n_estimators=200, random_state=42, verbose=-1)
    else:  # regression / timeseries
        models["RandomForest"] = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        models["GradientBoosting"] = GradientBoostingRegressor(n_estimators=200, random_state=42)
        models["Ridge"] = Ridge()
        if HAS_XGB:
            models["XGBoost"] = XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
        if HAS_LGB:
            models["LightGBM"] = LGBMRegressor(n_estimators=200, random_state=42, verbose=-1)

    return models


def _get_cv_scorer(task_type: str) -> str:
    if task_type == "binary":
        return "roc_auc"
    elif task_type == "multiclass":
        return "f1_macro"
    else:
        return "r2"


def run_automl(
    X: np.ndarray,
    y: np.ndarray,
    task_type: str,
    n_splits: int = 5,
    progress_callback=None,
) -> tuple[Any, dict[str, dict]]:
    """
    複数モデルを交差検証で評価し、最優秀モデルを全データで学習して返す。

    Returns
    -------
    best_model  : 学習済みモデル
    cv_results  : {model_name: {"mean": float, "std": float, "scores": list}}
    """
    candidate_models = _get_candidate_models(task_type)
    scorer = _get_cv_scorer(task_type)

    if task_type in ("binary", "multiclass"):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    cv_results = {}
    best_name = None
    best_score = -np.inf

    total = len(candidate_models)
    for i, (name, model) in enumerate(candidate_models.items()):
        if progress_callback:
            progress_callback(i / total, f"{name} を評価中...")
        try:
            scores = cross_val_score(model, X, y, cv=cv, scoring=scorer, n_jobs=-1)
            mean_score = float(np.mean(scores))
            cv_results[name] = {
                "mean": mean_score,
                "std": float(np.std(scores)),
                "scores": scores.tolist(),
            }
            if mean_score > best_score:
                best_score = mean_score
                best_name = name
        except Exception as e:
            cv_results[name] = {"mean": None, "std": None, "scores": [], "error": str(e)}

    if progress_callback:
        progress_callback(1.0, f"最良モデル「{best_name}」を全データで学習中...")

    # 最良モデルを全データで学習
    best_model = candidate_models[best_name]
    best_model.fit(X, y)

    if progress_callback:
        progress_callback(1.0, "学習完了")

    return best_model, cv_results, best_name, scorer
