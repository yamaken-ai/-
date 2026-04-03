"""
predictor.py
学習済みモデルを使って新規データの予測を行うモジュール
"""
import io
import numpy as np
import pandas as pd
from typing import Any


def predict_new_data(
    model: Any,
    X_new: np.ndarray,
    task_type: str,
    target_encoder=None,
) -> pd.DataFrame:
    """
    学習済みモデルで新規データを予測し、結果DataFrameを返す。

    Returns
    -------
    result_df : 予測列を付与したDataFrame
    """
    result = {}

    if task_type in ("binary", "multiclass"):
        y_pred_enc = model.predict(X_new)

        # クラスラベルに逆変換
        if target_encoder is not None:
            y_pred = target_encoder.inverse_transform(y_pred_enc)
        else:
            y_pred = y_pred_enc

        result["予測クラス"] = y_pred

        # 確率スコア
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_new)
            if target_encoder is not None:
                class_names = list(target_encoder.classes_)
            else:
                class_names = [f"クラス{i}" for i in range(proba.shape[1])]
            for i, cname in enumerate(class_names):
                result[f"確率_{cname}"] = proba[:, i].round(4)

    else:  # regression / timeseries
        y_pred = model.predict(X_new)
        result["予測値"] = y_pred.round(4)

    return pd.DataFrame(result)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """DataFrameをUTF-8 BOM付きCSVのbytesに変換（Excelで文字化けしないように）"""
    return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
