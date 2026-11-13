# 大腦① 駕駛狀態分類器評估（模型 vs baseline）

- 訓練時間：2026-10-02T05:44:15；視窗 90 幀／stride 8；epochs 30
- 視窗數：train 3676／val 2164／test 1687（**照人切分**）
- 人：train ['50', '51', '56', '57']；val ['52', '60']；test ['53', '54']
- **測試集 macro-F1（只算資料裡有的類別 ['normal', 'drowsiness']）：模型 0.358 vs baseline（門檻＋計時）0.372**
- 附註（舊算法）：四類 macro-F1 缺類算 0 → 模型 0.358 vs baseline 0.248；此數字被缺類拉低，兩類與四類不能互比，僅供對照。

## 只看可信視窗（window_is_trustworthy）的結果
- 測試視窗 1687／1687 個可信（訓練資料預設已濾掉不可信視窗，所以通常等於全部）
- balanced accuracy：模型 0.441 vs baseline 0.473
- drowsy recall：模型 0.708 vs baseline 0.000

## 模型（1D-CNN）
```
              precision    recall  f1-score   support

      normal      0.500     0.174     0.258      1057
  drowsiness      0.338     0.708     0.458       630
     yawning      0.000     0.000     0.000         0
 inattention      0.000     0.000     0.000         0

    accuracy                          0.373      1687
   macro avg      0.210     0.221     0.179      1687
weighted avg      0.440     0.373     0.333      1687

```
### 混淆矩陣
| 真實＼預測 | normal | drowsiness | yawning | inattention |
|---|---|---|---|---|
| normal | 184 | 873 | 0 | 0 |
| drowsiness | 184 | 446 | 0 | 0 |
| yawning | 0 | 0 | 0 | 0 |
| inattention | 0 | 0 | 0 | 0 |

## Baseline（現有門檻＋計時規則）
```
              precision    recall  f1-score   support

      normal      0.613     0.945     0.744      1057
  drowsiness      0.000     0.000     0.000       630
     yawning      0.000     0.000     0.000         0
 inattention      0.000     0.000     0.000         0

    accuracy                          0.592      1687
   macro avg      0.153     0.236     0.186      1687
weighted avg      0.384     0.592     0.466      1687

```
### 混淆矩陣
| 真實＼預測 | normal | drowsiness | yawning | inattention |
|---|---|---|---|---|
| normal | 999 | 10 | 0 | 48 |
| drowsiness | 630 | 0 | 0 | 0 |
| yawning | 0 | 0 | 0 | 0 |
| inattention | 0 | 0 | 0 | 0 |
