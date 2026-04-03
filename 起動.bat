@echo off
chcp 65001 > nul
echo ========================================
echo  AutoML 予測アプリ セットアップ＆起動
echo ========================================
echo.

echo [1/2] ライブラリをインストール中...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo エラー: ライブラリのインストールに失敗しました
    pause
    exit /b 1
)

echo.
echo [2/2] アプリを起動中...
echo ブラウザが自動で開きます（http://localhost:8501）
echo アプリを終了するには、このウィンドウで Ctrl+C を押してください
echo.
streamlit run app.py

pause
