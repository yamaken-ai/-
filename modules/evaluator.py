"""
evaluator.py
モデル評価指標の計算とグラフ描画モジュール
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report,
)
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
import streamlit as st
from typing import Any


def show_cv_results(cv_results: dict, best_name: str, scorer: str):
    """交差検証結果をPlotlyグラフで表示"""
    names, means, stds = [], [], []
    for name, res in cv_results.items():
        if res["mean"] is not None:
            names.append(name)
            means.append(res["mean"])
            stds.append(res["std"])

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names,
        y=means,
        error_y=dict(type="data", array=stds),
        marker_color=["#FF6B35" if n == best_name else "#4ECDC4" for n in names],
        text=[f"{m:.4f}" for m in means],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"モデル比較（交差検証スコア: {scorer}）",
        xaxis_title="モデル",
        yaxis_title=f"{scorer} スコア",
        height=400,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # 詳細テーブル
    rows = []
    for name, res in cv_results.items():
        row = {"モデル": name}
        if res["mean"] is not None:
            row["平均スコア"] = f"{res['mean']:.4f}"
            row["標準偏差"] = f"{res['std']:.4f}"
            row["最良"] = "★" if name == best_name else ""
        else:
            row["平均スコア"] = f"エラー: {res.get('error','')}"
            row["標準偏差"] = "-"
            row["最良"] = ""
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


def show_classification_metrics(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    task_type: str,
    class_names: list | None,
    n_splits: int = 5,
):
    """分類タスクの評価指標を表示（OOF予測使用）"""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    try:
        y_pred = cross_val_predict(model, X, y, cv=cv, method="predict")
        y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    except Exception:
        y_pred = cross_val_predict(model, X, y, cv=cv)
        y_prob = None

    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average="macro")

    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{acc:.4f}")
    col2.metric("F1 (macro)", f"{f1:.4f}")

    if task_type == "binary" and y_prob is not None:
        auc = roc_auc_score(y, y_prob[:, 1])
        st.metric("AUC-ROC", f"{auc:.4f}")
        _plot_roc_curve(y, y_prob[:, 1])

    # 混同行列
    cm = confusion_matrix(y, y_pred)
    labels = class_names if class_names else [str(i) for i in range(cm.shape[0])]
    fig = px.imshow(
        cm,
        labels=dict(x="予測", y="実際", color="件数"),
        x=labels, y=labels,
        color_continuous_scale="Blues",
        text_auto=True,
        title="混同行列",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("分類レポート（詳細）"):
        report = classification_report(y, y_pred, target_names=labels, output_dict=True)
        st.dataframe(pd.DataFrame(report).T, use_container_width=True)


def _plot_roc_curve(y_true, y_score):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={auc:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="ランダム"))
    fig.update_layout(
        title="ROC曲線",
        xaxis_title="偽陽性率",
        yaxis_title="真陽性率",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


def show_regression_metrics(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
):
    """回帰タスクの評価指標を表示（OOF予測使用）"""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X, y, cv=cv)

    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)

    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", f"{mae:.4f}")
    col2.metric("RMSE", f"{rmse:.4f}")
    col3.metric("R²", f"{r2:.4f}")

    # 実測 vs 予測 散布図
    fig = px.scatter(
        x=y, y=y_pred,
        labels={"x": "実測値", "y": "予測値"},
        title="実測値 vs 予測値",
        opacity=0.6,
    )
    min_val = min(y.min(), y_pred.min())
    max_val = max(y.max(), y_pred.max())
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode="lines", line=dict(dash="dash", color="red"), name="完全一致線"
    ))
    st.plotly_chart(fig, use_container_width=True)

    # 残差プロット
    residuals = y - y_pred
    fig2 = px.scatter(
        x=y_pred, y=residuals,
        labels={"x": "予測値", "y": "残差"},
        title="残差プロット",
        opacity=0.6,
    )
    fig2.add_hline(y=0, line_dash="dash", line_color="red")
    st.plotly_chart(fig2, use_container_width=True)
