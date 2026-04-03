"""
preprocessor.py
欠損値処理・正規化・エンコーディングなど自動前処理を行うモジュール
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Optional


class AutoPreprocessor:
    """
    学習データに fit し、学習・予測データの両方に同一の変換を適用する前処理器。
    """

    def __init__(self):
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler: Optional[StandardScaler] = None
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.numeric_fill_values: dict[str, float] = {}
        self.categorical_fill_values: dict[str, str] = {}
        self.drop_cols: list[str] = []          # 欠損率が高すぎる列
        self.feature_cols: list[str] = []       # 最終的に使用する特徴量列
        self.target_encoder: Optional[LabelEncoder] = None
        self.target_classes_: Optional[list] = None

    def fit_transform(
        self,
        df: pd.DataFrame,
        target_col: str,
        task_type: str,
        missing_threshold: float = 0.8,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        学習データに対して前処理を fit & transform する。

        Returns
        -------
        X : np.ndarray  特徴量行列
        y : np.ndarray  ターゲットベクトル
        """
        df = df.copy()

        # --- ターゲット列を分離 ---
        y_raw = df[target_col].copy()
        df = df.drop(columns=[target_col])

        # --- 欠損率が高すぎる列を除外 ---
        missing_rate = df.isnull().mean()
        self.drop_cols = missing_rate[missing_rate >= missing_threshold].index.tolist()
        df = df.drop(columns=self.drop_cols)

        # --- 日付型列を数値に変換（Unix timestamp） ---
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].astype(np.int64) // 10**9
            elif df[col].dtype == object:
                try:
                    parsed = pd.to_datetime(df[col], infer_datetime_format=True)
                    df[col] = parsed.astype(np.int64) // 10**9
                except Exception:
                    pass

        # --- 数値列 / カテゴリ列を分類 ---
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        # --- 欠損値補完（数値: 中央値, カテゴリ: 最頻値） ---
        for col in self.numeric_cols:
            fill_val = df[col].median()
            self.numeric_fill_values[col] = fill_val
            df[col] = df[col].fillna(fill_val)

        for col in self.categorical_cols:
            fill_val = df[col].mode()[0] if not df[col].mode().empty else "unknown"
            self.categorical_fill_values[col] = fill_val
            df[col] = df[col].fillna(fill_val).astype(str)

        # --- カテゴリ変数をラベルエンコーディング ---
        for col in self.categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le

        # --- 数値列を標準化 ---
        self.feature_cols = df.columns.tolist()
        if self.numeric_cols:
            self.scaler = StandardScaler()
            df[self.numeric_cols] = self.scaler.fit_transform(df[self.numeric_cols])

        X = df.values

        # --- ターゲット処理 ---
        y_raw = y_raw.fillna(y_raw.mode()[0] if task_type != "regression" else y_raw.median())
        if task_type in ("binary", "multiclass"):
            self.target_encoder = LabelEncoder()
            y = self.target_encoder.fit_transform(y_raw.astype(str))
            self.target_classes_ = list(self.target_encoder.classes_)
        else:
            y = y_raw.values.astype(float)

        return X, y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        新規データに学習済み変換を適用する（ターゲット列なし）。
        """
        df = df.copy()

        # 欠損率高列を除外
        existing_drop = [c for c in self.drop_cols if c in df.columns]
        df = df.drop(columns=existing_drop)

        # 日付列変換
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].astype(np.int64) // 10**9
            elif df[col].dtype == object:
                try:
                    parsed = pd.to_datetime(df[col], infer_datetime_format=True)
                    df[col] = parsed.astype(np.int64) // 10**9
                except Exception:
                    pass

        # 数値列欠損補完
        for col in self.numeric_cols:
            if col in df.columns:
                df[col] = df[col].fillna(self.numeric_fill_values.get(col, 0))

        # カテゴリ列欠損補完 & エンコード
        for col in self.categorical_cols:
            if col in df.columns:
                fill_val = self.categorical_fill_values.get(col, "unknown")
                df[col] = df[col].fillna(fill_val).astype(str)
                le = self.label_encoders[col]
                # 未知クラスは最頻クラスに置換
                known = set(le.classes_)
                df[col] = df[col].apply(lambda x: x if x in known else le.classes_[0])
                df[col] = le.transform(df[col])

        # feature_cols に合わせて列を整列・補完
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_cols]

        # 標準化
        if self.scaler is not None and self.numeric_cols:
            num_cols_present = [c for c in self.numeric_cols if c in df.columns]
            df[num_cols_present] = self.scaler.transform(df[num_cols_present])

        return df.values


def get_preprocessing_summary(preprocessor: AutoPreprocessor) -> dict:
    """前処理の概要を辞書で返す"""
    return {
        "除外された列（欠損率過大）": preprocessor.drop_cols,
        "数値列数": len(preprocessor.numeric_cols),
        "カテゴリ列数": len(preprocessor.categorical_cols),
        "最終特徴量数": len(preprocessor.feature_cols),
    }
