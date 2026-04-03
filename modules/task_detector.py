"""
task_detector.py
ターゲット列のデータ特性から予測タスク種別を自動判定するモジュール
"""
import pandas as pd
from typing import Literal

TaskType = Literal["binary", "multiclass", "regression", "timeseries"]


def detect_task(
    df: pd.DataFrame,
    target_col: str,
    datetime_col: str | None = None,
) -> TaskType:
    """
    ターゲット列の特性に基づいてタスク種別を自動判定する。

    判定ロジック:
      - datetime_col が指定されている → timeseries
      - ターゲットが数値型 かつ ユニーク数 > 20 → regression
      - ユニーク数 == 2 → binary
      - ユニーク数 3〜20 → multiclass
      - それ以外（数値で連続値とみなせる）→ regression
    """
    if datetime_col is not None:
        return "timeseries"

    series = df[target_col].dropna()
    n_unique = series.nunique()
    is_numeric = pd.api.types.is_numeric_dtype(series)

    if is_numeric and n_unique > 20:
        return "regression"
    elif n_unique == 2:
        return "binary"
    elif 2 < n_unique <= 20:
        return "multiclass"
    else:
        return "regression"


TASK_LABELS = {
    "binary": "二値分類",
    "multiclass": "多値分類",
    "regression": "数値予測（回帰）",
    "timeseries": "時系列予測",
}

TASK_DESCRIPTIONS = {
    "binary": "ターゲットが2クラス（例：0/1、Yes/No）の分類問題",
    "multiclass": "ターゲットが3クラス以上の分類問題",
    "regression": "ターゲットが連続数値の回帰問題",
    "timeseries": "時刻情報を使った時系列予測",
}
