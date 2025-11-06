# GeoCLIP AGCAM - Attention Visualization

GeoCLIPモデルのattention機構を可視化するためのAGCAM実装です。

## 概要

このコードは、GeoCLIPモデルがどの画像領域に注目して地理的位置を予測しているかを可視化します。元のAGCAM手法をGeoCLIPに適応させ、CLIP Vision Transformerのattention weightsを利用しています。

## 機能

- **Attention Map生成**: GeoCLIPの予測に対するattention mapを生成
- **可視化**: 元画像、attention map、オーバーレイ画像を表示
- **特定GPS座標への注目**: 指定したGPS座標に対するattentionを可視化
- **複数画像対応**: バッチ処理で複数画像を処理可能

## インストール

必要な依存関係をインストール：

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本的な使用例

```python
from geoclip import GeoCLIP
from geoclip_agcam import GeoCLIP_AGCAM

# GeoCLIPモデルを読み込み
model = GeoCLIP()
model.eval()

# AGCAMインスタンスを作成
agcam = GeoCLIP_AGCAM(model)

# 画像のattention mapを生成
image_path = "your_image.jpg"
prediction_idx, cam, predicted_gps = agcam.generate_cam(image_path)

# 結果を可視化
agcam.visualize_cam(image_path, cam, predicted_gps, save_path="attention_map.png")

# クリーンアップ
agcam.cleanup()
```

### 特定のGPS座標に対するattention

```python
# 東京の座標を指定
tokyo_gps = (35.6762, 139.6503)

prediction_idx, cam, predicted_gps = agcam.generate_cam(
    image_path, 
    target_gps=tokyo_gps
)
```

### テストスクリプトの実行

```bash
python test_geoclip_agcam.py
```

## クラス説明

### GeoCLIP_AGCAM

GeoCLIPモデル用のAGCAM実装クラス。

#### 初期化パラメータ

- `model`: GeoCLIPモデルインスタンス
- `attention_matrix_layer`: attention行列を取得するレイヤー名
- `attention_grad_layer`: 勾配を取得するレイヤー名  
- `head_fusion`: ヘッド間の集約方法 ('sum', 'mean', 'max')
- `layer_fusion`: レイヤー間の集約方法 ('sum', 'mean', 'max')

#### 主要メソッド

- `generate_cam(image_path, target_gps=None, top_k=1)`: attention mapを生成
- `visualize_cam(image_path, cam, predicted_gps, save_path=None)`: 結果を可視化
- `cleanup()`: 登録したhookを削除

## 技術的詳細

### Attention抽出方法

1. **Forward Hook**: CLIP Vision TransformerのSelf-Attentionレイヤーからattention weightsを抽出
2. **Backward Hook**: 勾配情報を取得してattentionの重要度を計算
3. **CLS Token Focus**: CLSトークンのattentionのみを使用（GeoCLIPの分類に直接関連）

### CAM生成プロセス

1. 画像をGeoCLIPに入力し、予測を実行
2. 予測結果（または指定GPS）に対して逆伝播
3. 各レイヤーのattention weightsと勾配を取得
4. 正の勾配のみを使用してattentionを重み付け
5. 全ヘッド・全レイヤーを集約してCAMを生成

### 代替手法

CLIP内部のattention抽出が困難な場合、入力画像に対する勾配ベースのCAMも提供。

## 出力例

生成される可視化には以下が含まれます：

1. **元画像**: 入力画像
2. **Attention Map**: 生成されたattention map（ヒートマップ）
3. **オーバーレイ**: 元画像とattention mapの重ね合わせ
4. **予測GPS座標**: モデルが予測したGPS座標

## 注意事項

- GeoCLIPはCLIP ViT-Large/14を使用しているため、14x14のパッチサイズでattentionが計算されます
- メモリ使用量が大きいため、大きな画像や大量の画像処理時は注意が必要
- hookの登録/削除を適切に行うため、使用後は必ず`cleanup()`を呼び出してください

## トラブルシューティング

### よくある問題

1. **Attention抽出エラー**: 代替手法（勾配ベース）が自動的に使用されます
2. **メモリ不足**: バッチサイズを小さくするか、画像サイズを縮小してください
3. **可視化エラー**: matplotlib、opencv-pythonが正しくインストールされているか確認

### デバッグ

テストスクリプトを実行して動作確認：

```bash
python test_geoclip_agcam.py
```

## ライセンス

元のAGCAM論文およびGeoCLIPのライセンスに従います。