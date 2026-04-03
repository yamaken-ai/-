"""
explainer.py
SHAP値を用いた予測理由の可視化モジュール
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def compute_shap(model, X: np.ndarray, feature_names: list, task_type: str, max_samples: int = 200):
    """
    SHAP値を計算して返す。
    サンプル数が多い場合はサブサンプリングする。
    """
    if not HAS_SHAP:
        return None, None

    X_sample = X[:max_samples] if len(X) > max_samples else X

    model_name = type(model).__name__

    try:
        if "XGB" in model_name or "LGBM" in model_name or "GradientBoosting" in model_name or "RandomForest" in model_name:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        else:
            # LinearExplainer / KernelExplainer フォールバック
            background = shap.sample(X_sample, min(50, len(X_sample)))
            if task_type == "regression":
                explainer = shap.KernelExplainer(model.predict, background)
            else:
                explainer = shap.KernelExplainer(model.predict_proba, background)
            shap_values = explainer.shap_values(X_sample)
    except Exception as e:
        st.warning(f"SHAP計算でエラーが発生しました: {e}")
        return None, None

    return shap_values, X_sample


def show_feature_importance(shap_values, feature_names: list, task_type: str, class_names: list | None = None):
    """
    SHAP値に基づくグローバル特徴量重要度（Bar chart）を表示する。
    """
    if shap_values is None:
        st.info("SHAP値の計算に失敗したため、モデル固有の特徴量重要度を使用します。")
        return

    # 多値分類の場合 shap_values はリスト
    if isinstance(shap_values, list):
        # 各クラスの絶対値の平均をとる
        shap_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        shap_abs = np.abs(shap_values)

    mean_abs_shap = np.mean(shap_abs, axis=0)
    importance_df = pd.DataFrame({
        "特徴量": feature_names,
        "平均|SHAP値|": mean_abs_shap,
    }).sort_values("平均|SHAP値|", ascending=True)

    # 上位20件のみ表示
    top_n = min(20, len(importance_df))
    importance_df = importance_df.tail(top_n)

    fig = px.bar(
        importance_df,
        x="平均|SHAP値|",
        y="特徴量",
        orientation="h",
        title="特徴量重要度（SHAP値ベース）",
        color="平均|SHAP値|",
        color_continuous_scale="Oranges",
    )
    fig.update_layout(height=max(400, top_n * 22), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def show_shap_summary(shap_values, X_sample: np.ndarray, feature_names: list, task_type: str):
    """
    SHAP Summary Plot（Beeswarm）を matplotlib で描画して Streamlit に表示。
    """
    if shap_values is None or not HAS_SHAP:
        return

    st.subheader("SHAP Summary Plot（特徴量の影響方向）")
    fig, ax = plt.subplots(figsize=(10, min(8, len(feature_names) * 0.4 + 2)))

    # 多値分類の場合は最初のクラスのみ表示
    sv = shap_values[0] if isinstance(shap_values, list) else shap_values

    shap.summary_plot(
        sv,
        X_sample,
        feature_names=feature_names,
        show=False,
        max_display=20,
        plot_size=None,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def show_single_prediction_explanation(
    shap_values,
    X_sample: np.ndarray,
    feature_names: list,
    sample_idx: int,
    task_type: str,
    class_names: list | None = None,
):
    """
    指定した1サンプルの予測理由をウォーターフォールチャートで表示。
    """
    if shap_values is None:
        return

    # 多値分類: ユーザーが選んだクラスのSHAP値
    if isinstance(shap_values, list):
        if class_names:
            class_sel = st.selectbox("表示するクラス", class_names)
            class_idx = class_names.index(class_sel)
        else:
            class_idx = 0
        sv_row = shap_values[class_idx][sample_idx]
    else:
        sv_row = shap_values[sample_idx]

    # 各特徴量のSHAP値を棒グラフで表示
    contrib_df = pd.DataFrame({
        "特徴量": feature_names,
        "SHAP値": sv_row,
    }).sort_values("SHAP値", key=abs, ascending=False).head(15)

    colors = ["#FF6B35" if v > 0 else "#4ECDC4" for v in contrib_df["SHAP値"]]
    fig = go.Figure(go.Bar(
        x=contrib_df["SHAP値"],
        y=contrib_df["特徴量"],
        orientation="h",
        marker_color=colors,
    ))
    fig.update_layout(
        title=f"サンプル #{sample_idx + 1} の予測理由（上位15特徴量）",
        xaxis_title="SHAP値（正: 予測を押し上げ / 負: 押し下げ）",
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)


def show_model_feature_importance_fallback(model, feature_names: list):
    """
    SHAPが使えない場合のフォールバック: モデル固有の feature_importances_ を表示
    """
    if not hasattr(model, "feature_importances_"):
        st.info("このモデルは特徴量重要度の直接取得に対応していません。")
        return

    importance_df = pd.DataFrame({
        "特徴量": feature_names,
        "重要度": model.feature_importances_,
    }).sort_values("重要度", ascending=True).tail(20)

    fig = px.bar(
        importance_df,
        x="重要度",
        y="特徴量",
        orientation="h",
        title="特徴量重要度（モデル固有）",
        color="重要度",
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig, use_container_width=True)
