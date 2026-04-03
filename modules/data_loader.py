"""
data_loader.py
CSVまたはTSVファイルを読み込み、基本的なデータ情報を返すモジュール
"""
import io
import pandas as pd
import streamlit as st


def load_data(uploaded_file) -> pd.DataFrame:
    """
    アップロードされたファイルをDataFrameに読み込む。
    CSV / TSV を自動判別する。
    """
    filename = uploaded_file.name.lower()
    content = uploaded_file.read()

    if filename.endswith(".tsv"):
        df = pd.read_csv(io.BytesIO(content), sep="\t", encoding="utf-8-sig")
    elif filename.endswith(".csv"):
        # まずカンマ区切りを試み、失敗したらタブ区切りにフォールバック
        try:
            df = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
        except Exception:
            df = pd.read_csv(io.BytesIO(content), sep="\t", encoding="utf-8-sig")
    else:
        raise ValueError(f"非対応のファイル形式です: {filename}")

    return df


def show_data_overview(df: pd.DataFrame):
    """データの基本情報をStreamlitに表示する"""
    st.subheader("データ概要")
    col1, col2, col3 = st.columns(3)
    col1.metric("行数", f"{len(df):,}")
    col2.metric("列数", f"{len(df.columns):,}")
    col3.metric("欠損セル数", f"{df.isnull().sum().sum():,}")

    with st.expander("先頭データを確認", expanded=True):
        st.dataframe(df.head(10), use_container_width=True)

    with st.expander("列の型・欠損情報"):
        info_df = pd.DataFrame({
            "列名": df.columns,
            "データ型": df.dtypes.values,
            "欠損数": df.isnull().sum().values,
            "欠損率(%)": (df.isnull().sum().values / len(df) * 100).round(2),
            "ユニーク数": [df[c].nunique() for c in df.columns],
        })
        st.dataframe(info_df, use_container_width=True)

    with st.expander("数値列の統計量"):
        st.dataframe(df.describe(), use_container_width=True)
