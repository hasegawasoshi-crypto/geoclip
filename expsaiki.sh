#!/bin/bash

# 処理対象の画像ファイルが格納されているディレクトリのパスを指定
IMAGE_DIRECTORY="tsukuba"

# 📄 プログラムA (Pythonスクリプト) の絶対パスを指定
PYTHON_SCRIPT_PATH="example.py"

# 結果を保存するCSVファイルのパス
OUTPUT_FILE="results.csv"

# 出力ファイルのヘッダーを初期化
echo "filename,output_value" > "$OUTPUT_FILE"

# 指定されたディレクトリ内の全てのファイルに対してループ処理を実行
for filepath in "$IMAGE_DIRECTORY"/*; do
    # 対象がファイルであることを確認
    if [ -f "$filepath" ]; then
        # 現在処理中のファイル名を表示
        echo "Processing: $filepath"

        # 🐍 uv run を用いてPythonスクリプトを実行し、引数としてファイルパスを渡す
        # uv run [実行したいコマンド] -- [コマンドへの引数] という形式がより厳密ですが、
        # この場合は直接引数を渡しても多くの場合で動作します。
        result=$(uv run python "$PYTHON_SCRIPT_PATH" "$filepath")

        # ファイル名とプログラムの出力をCSV形式でファイルに追記
        filename=$(basename "$filepath")
        echo "$filename,$result" >> "$OUTPUT_FILE"
    fi
done

echo "All processing is complete. Results are saved in $OUTPUT_FILE"