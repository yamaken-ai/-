"""
app.py
AutoML予測アプリ - メインエントリポイント
Prediction Oneライクな自動予測分析WebアプリをStreamlitで実装
"""
import streamlit as st
import pandas as pd
import numpy as np

# ─── ページ設定 ────────────────────────────────────────────
st.set_page_config(
    page_title="AutoML 予測アプリ",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── モジュールインポート ───────────────────────────────────
from modules.data_loader import load_data, show_data_overview
from modules.task_detector import detect_task, TASK_LABELS, TASK_DESCRIPTIONS
from modules.preprocessor import AutoPreprocessor, get_preprocessing_summary
from modules.auto_modeler import run_automl
from modules.evaluator import show_cv_results, show_classification_metrics, show_regression_metrics
from modules.explainer import (
    compute_shap,
    show_feature_importance,
    show_shap_summary,
    show_single_prediction_explanation,
    show_model_feature_importance_fallback,
    HAS_SHAP,
)
from modules.predictor import predict_new_data, df_to_csv_bytes


# ─── CSS スタイル ──────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .step-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .info-box {
        background: #f0f4ff;
        border-left: 4px solid #667eea;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .metric-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ─── セッションステートの初期化 ─────────────────────────────
def init_state():
    defaults = {
        "df": None,
        "target_col": None,
        "datetime_col": None,
        "task_type": None,
        "preprocessor": None,
        "X_train": None,
        "y_train": None,
        "model": None,
        "best_name": None,
        "cv_results": None,
        "scorer": None,
        "shap_values": None,
        "X_sample": None,
        "feature_names": None,
        "trained": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─── ヘッダー ─────────────────────────────────────────────
st.markdown('<p class="main-title">🔮 AutoML 予測アプリ</p>', unsafe_allow_html=True)
st.markdown("データをアップロードするだけで **自動前処理 → モデル構築 → 評価 → 予測理由の可視化** を一貫して実行します。")
st.divider()


# ═══════════════════════════════════════════════════════════
# STEP 1: データアップロード
# ═══════════════════════════════════════════════════════════
st.markdown('<span class="step-badge">STEP 1</span>', unsafe_allow_html=True)
st.subheader("データアップロード")

uploaded_file = st.file_uploader(
    "CSV または TSV ファイルをアップロードしてください",
    type=["csv", "tsv"],
    help="UTF-8 または UTF-8 BOM 形式のファイルを推奨します。",
)

if uploaded_file is not None:
    # ファイルが新しく変わった場合のみ再読み込み＆trained リセット
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if file_id != st.session_state.get("current_file_id"):
        try:
            df = load_data(uploaded_file)
            st.session_state["df"] = df
            st.session_state["trained"] = False  # 再学習フラグリセット
            st.session_state["current_file_id"] = file_id
            st.success(f"✅ ファイル読み込み完了: {len(df):,} 行 × {len(df.columns):,} 列")
        except Exception as e:
            st.error(f"ファイルの読み込みに失敗しました: {e}")

if st.session_state["df"] is not None:
    df = st.session_state["df"]
    show_data_overview(df)
    st.divider()

    # ═══════════════════════════════════════════════════════
    # STEP 2: ターゲット選択 & タスク判定
    # ═══════════════════════════════════════════════════════
    st.markdown('<span class="step-badge">STEP 2</span>', unsafe_allow_html=True)
    st.subheader("予測設定")

    col_left, col_right = st.columns(2)

    with col_left:
        target_col = st.selectbox(
            "予測したい列（ターゲット）を選択",
            options=df.columns.tolist(),
            index=len(df.columns) - 1,
            help="予測したいアウトカム変数を選んでください。",
        )

        datetime_col = st.selectbox(
            "日時列（時系列予測の場合のみ選択、不要なら「なし」）",
            options=["なし"] + df.columns.tolist(),
        )
        datetime_col = None if datetime_col == "なし" else datetime_col

    with col_right:
        # 自動判定
        auto_task = detect_task(df, target_col, datetime_col)
        task_options = list(TASK_LABELS.keys())
        task_labels_list = [TASK_LABELS[t] for t in task_options]

        manual_task_label = st.selectbox(
            "タスク種別（自動判定されますが変更可能）",
            options=task_labels_list,
            index=task_options.index(auto_task),
        )
        task_type = task_options[task_labels_list.index(manual_task_label)]

        st.markdown(f"""
        <div class="info-box">
        <b>判定結果:</b> {TASK_LABELS[task_type]}<br>
        <small>{TASK_DESCRIPTIONS[task_type]}</small>
        </div>
        """, unsafe_allow_html=True)

    # 除外したい列を選択
    with st.expander("使用しない列を除外（任意）"):
        exclude_cols = st.multiselect(
            "予測に使わない列を選択",
            options=[c for c in df.columns if c != target_col],
        )

    n_splits = st.slider("交差検証の分割数 (k-fold)", min_value=3, max_value=10, value=5)

    st.session_state["target_col"] = target_col
    st.session_state["datetime_col"] = datetime_col
    st.session_state["task_type"] = task_type
    st.divider()

    # ═══════════════════════════════════════════════════════
    # STEP 3: 学習実行
    # ═══════════════════════════════════════════════════════
    st.markdown('<span class="step-badge">STEP 3</span>', unsafe_allow_html=True)
    st.subheader("自動モデリング")

    train_btn = st.button("🚀 学習を開始する", type="primary", use_container_width=True)

    if train_btn:
        with st.spinner("前処理・モデル選択・交差検証を実行中..."):
            progress_bar = st.progress(0.0, text="前処理中...")
            status_text = st.empty()

            try:
                # 除外列 + ターゲット列を除いてfeatureを作る
                feature_df = df.drop(columns=exclude_cols + [target_col], errors="ignore")
                if datetime_col and datetime_col in feature_df.columns:
                    # 時系列の場合は日時を数値特徴として残す
                    pass

                # 前処理
                preprocessor = AutoPreprocessor()
                train_df = pd.concat([feature_df, df[[target_col]]], axis=1)
                X, y = preprocessor.fit_transform(train_df, target_col, task_type)

                progress_bar.progress(0.2, text="前処理完了。モデル評価中...")

                def on_progress(frac, msg):
                    progress_bar.progress(0.2 + frac * 0.75, text=msg)

                model, cv_results, best_name, scorer = run_automl(
                    X, y, task_type, n_splits=n_splits, progress_callback=on_progress
                )

                # セッション保存
                st.session_state.update({
                    "preprocessor": preprocessor,
                    "X_train": X,
                    "y_train": y,
                    "model": model,
                    "best_name": best_name,
                    "cv_results": cv_results,
                    "scorer": scorer,
                    "feature_names": preprocessor.feature_cols,
                    "trained": True,
                })

                progress_bar.progress(1.0, text="学習完了!")
                st.success(f"✅ 最良モデル: **{best_name}**（{scorer} = {cv_results[best_name]['mean']:.4f}）")

            except Exception as e:
                st.error(f"学習中にエラーが発生しました: {e}")
                st.exception(e)

    # ═══════════════════════════════════════════════════════
    # STEP 4: 評価結果の表示
    # ═══════════════════════════════════════════════════════
    if st.session_state["trained"]:
        st.divider()
        st.markdown('<span class="step-badge">STEP 4</span>', unsafe_allow_html=True)
        st.subheader("モデル評価")

        model = st.session_state["model"]
        X = st.session_state["X_train"]
        y = st.session_state["y_train"]
        preprocessor = st.session_state["preprocessor"]
        task_type = st.session_state["task_type"]
        cv_results = st.session_state["cv_results"]
        best_name = st.session_state["best_name"]
        scorer = st.session_state["scorer"]
        feature_names = st.session_state["feature_names"]

        # 前処理サマリ
        with st.expander("前処理サマリ"):
            summary = get_preprocessing_summary(preprocessor)
            for k, v in summary.items():
                st.write(f"**{k}:** {v}")

        # モデル比較グラフ
        st.subheader("モデル比較（交差検証）")
        show_cv_results(cv_results, best_name, scorer)

        # 詳細評価指標
        st.subheader("詳細評価指標")
        if task_type in ("binary", "multiclass"):
            show_classification_metrics(
                model, X, y, task_type,
                class_names=preprocessor.target_classes_,
                n_splits=n_splits,
            )
        else:
            show_regression_metrics(model, X, y, n_splits=n_splits)

        # ═══════════════════════════════════════════════════
        # STEP 5: 予測理由の可視化（SHAP）
        # ═══════════════════════════════════════════════════
        st.divider()
        st.markdown('<span class="step-badge">STEP 5</span>', unsafe_allow_html=True)
        st.subheader("予測理由の可視化（SHAP）")

        if not HAS_SHAP:
            st.warning("SHAPライブラリがインストールされていません。`pip install shap` を実行してください。")
            show_model_feature_importance_fallback(model, feature_names)
        else:
            with st.spinner("SHAP値を計算中（初回は時間がかかる場合があります）..."):
                shap_values, X_sample = compute_shap(model, X, feature_names, task_type)
                st.session_state["shap_values"] = shap_values
                st.session_state["X_sample"] = X_sample

            tab1, tab2, tab3 = st.tabs(["特徴量重要度", "Summary Plot", "個別予測の理由"])

            with tab1:
                show_feature_importance(shap_values, feature_names, task_type, preprocessor.target_classes_)
                if shap_values is None:
                    show_model_feature_importance_fallback(model, feature_names)

            with tab2:
                show_shap_summary(shap_values, X_sample, feature_names, task_type)

            with tab3:
                n_samples = len(X_sample)
                sample_idx = st.slider(
                    "確認するサンプルのインデックス",
                    min_value=0, max_value=n_samples - 1, value=0
                )
                show_single_prediction_explanation(
                    shap_values, X_sample, feature_names, sample_idx,
                    task_type, preprocessor.target_classes_
                )

        # ═══════════════════════════════════════════════════
        # STEP 6: 新規データへの予測
        # ═══════════════════════════════════════════════════
        st.divider()
        st.markdown('<span class="step-badge">STEP 6</span>', unsafe_allow_html=True)
        st.subheader("新規データへの予測")

        st.info(
            "ターゲット列を含まない新規データ（CSV/TSV）をアップロードすると、予測結果をダウンロードできます。"
        )

        new_file = st.file_uploader(
            "予測対象データをアップロード（ターゲット列不要）",
            type=["csv", "tsv"],
            key="predict_upload",
        )

        if new_file is not None:
            try:
                from modules.data_loader import load_data as _load
                new_df = _load(new_file)
                st.write(f"読み込み完了: {len(new_df):,} 行")
                st.dataframe(new_df.head(5), use_container_width=True)

                # ターゲット列があれば除外
                if target_col in new_df.columns:
                    new_df = new_df.drop(columns=[target_col])

                # 除外列も落とす
                new_df = new_df.drop(columns=exclude_cols, errors="ignore")

                # 前処理 transform
                X_new = preprocessor.transform(new_df)

                # 予測
                pred_df = predict_new_data(
                    model, X_new, task_type,
                    target_encoder=preprocessor.target_encoder,
                )

                result_df = pd.concat([new_df.reset_index(drop=True), pred_df], axis=1)

                st.subheader("予測結果プレビュー")
                st.dataframe(result_df.head(20), use_container_width=True)

                csv_bytes = df_to_csv_bytes(result_df)
                st.download_button(
                    label="📥 予測結果をCSVダウンロード",
                    data=csv_bytes,
                    file_name="prediction_results.csv",
                    mime="text/csv",
                    type="primary",
                )

            except Exception as e:
                st.error(f"予測中にエラーが発生しました: {e}")
                st.exception(e)

# ─── フッター ─────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small>AutoML 予測アプリ | Powered by scikit-learn, XGBoost, LightGBM, SHAP, Streamlit</small></center>",
    unsafe_allow_html=True,
)
