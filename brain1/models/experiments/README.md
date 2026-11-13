# 實驗模型（不會被即時系統載入）

即時系統只載入 `models/fatigue_cnn.pt` ＋ `models/fatigue_cnn.json`；這個資料夾放的是**還沒達標、不該上線**的訓練結果，供報告與之後比較。

| 檔案 | 資料 | 測試集（照人切）結果 | 結論 |
|---|---|---|---|
| `fatigue_cnn_v0_uta8.*`（2026-10-02） | UTA-RLDD 8 人，normal／drowsiness 兩類，各 150 秒；舊特徵（mar_norm 分母無下限）、未濾不可信視窗 | **舊算法**（四類平均、缺類算 0，且 baseline 是舊版規則）：模型 macro-F1 0.348、準確率 35.1%；baseline 0.337、準確率 66.8%。present-classes 版本未重算（v0 的特徵與資料處理已被 v1 取代） | **輸給 baseline**，4 人訓練過擬合、整段一標籤雜訊大，也學到了「每段影片的校正偏移」。 |
| `fatigue_cnn_v1_uta8.*`（2026-10-02，最終審查修正後重訓） | 同一批 8 人；mar_norm 分母下限 0.05、濾掉不可信視窗（共 7527 個可信視窗）、baseline 改成與即時門檻一致 | **只算資料裡有的類別（normal／drowsiness）**：模型 macro-F1 0.358 vs baseline 0.372；可信視窗 balanced accuracy 模型 0.441 vs baseline 0.473；drowsy recall 模型 0.708 vs baseline 0.000（但 normal recall 只有 0.174，模型大多數時間猜 drowsiness） | **仍不該上線**：比 baseline 略差、比隨機（balanced accuracy 0.5）差；drowsy recall 高是因為幾乎都猜 drowsiness。測試只有 2 位受試者（53、54），數字僅供參考。 |

要正式啟用某個模型：把它複製成 `models/fatigue_cnn.pt` 與 `models/fatigue_cnn.json`（meta 的欄位、類別、視窗必須與程式常數一致，否則分類器會自動退回門檻路徑）。
