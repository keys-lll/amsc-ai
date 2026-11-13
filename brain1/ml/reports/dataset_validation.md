# 訓練前資料驗證報告（路八）

- 產生時間：2026-10-03T21:06:54　來源：dmd, dmd_distraction, nitymed_fl3d, uta
- 錄影總數 95：PASS 39、WARN 54、FAIL 2（一筆錄影的狀態＝十項中最差的；N/A 不計）。FAIL 的錄影，`train_stats_lr` 會自動排除。
- 十項：pairing 配對（含標註 uri 與原始資料夾一對一）／frames 幀數／frame_alignment FL3D 影像對齊（frame<N>.jpg vs 影片第 N±30 幀，0 位移相似度 >=0.95 且最佳位移在 ±1 內）／source_identity（用同一條 MediaPipe 路徑重算 EAR／MAR 與 CSV 比對，容差 1e-3）／label_vs_measure 標籤與量測／availability 可用率（**這兩項最差只到 WARN，一律需人工裁定，不自動排除**）／reference 基準／labels 視窗標籤／integrity 完整性／visual 目視 contact sheet。
- 排除只來自：結構性 FAIL（pairing、frames、frame_alignment、source_identity、integrity、reference 算不出來、labels 無視窗）與人工裁定檔 `ml/reports/validation_review.json` 的 exclude；其餘一律 WARN 並列出。

## 總表（每筆錄影一列；P＝PASS、W＝WARN、F＝FAIL、-＝N/A）

| 來源 | 受試者／片 | 錄影 | pairing | frames | frame_alignment | source_identity | label_vs_measure | reference | availability | labels | integrity | visual | 總評 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dmd | gA-1 | gA_1_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gA-5 | gA_5_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gB-10 | gB_10_s5_20190312T103520 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gB-10 | gB_10_s5_20190313T141728 | P | P | - | P | P | P | P | P | W | P | WARN |
| dmd | gB-6 | gB_6_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gB-7 | gB_7_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gB-9 | gB_9_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gC-13 | gC_13_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gC-14 | gC_14_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gE-29 | gE_29_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gF-23 | gF_23_s5_20190311T101919 | P | P | - | P | P | P | P | P | W | P | WARN |
| dmd | gF-23 | gF_23_s5_20190314T134953 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gZ-33 | gZ_33_s5_20190404T092907 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gZ-33 | gZ_33_s5_20190404T150229 | P | P | - | P | P | P | P | P | W | P | WARN |
| dmd | gZ-36 | gZ_36_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd | gZ-37 | gZ_37_s5 | P | P | - | P | P | P | P | P | P | P | PASS |
| dmd_distraction | gA-1 | gA_1_s1_20190308T093115 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gA-1 | gA_1_s2_20190308T092103 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gA-1 | gA_1_s3_20190314T143108 | P | P | - | P | - | P | P | F | P | P | FAIL |
| dmd_distraction | gA-5 | gA_5_s1_20190308T105700 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gA-5 | gA_5_s2_20190308T104646 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gA-5 | gA_5_s3_20190313T091035 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gB-10 | gB_10_s1_20190311T152454 | P | P | - | P | - | P | W | P | P | P | WARN |
| dmd_distraction | gB-10 | gB_10_s2_20190311T151521 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gB-10 | gB_10_s3_20190312T104046 | P | P | - | F | - | P | P | P | P | P | FAIL |
| dmd_distraction | gB-10 | gB_10_s3_20190313T142240 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gB-6 | gB_6_s1_20190311T135514 | P | P | - | P | - | W | P | P | P | P | WARN |
| dmd_distraction | gB-6 | gB_6_s2_20190311T134614 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gB-6 | gB_6_s3_20190313T134102 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gB-7 | gB_7_s1_20190311T142201 | P | P | - | P | - | P | W | P | P | P | WARN |
| dmd_distraction | gB-7 | gB_7_s2_20190311T141225 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gB-7 | gB_7_s3_20190313T135954 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gB-9 | gB_9_s1_20190307T163624 | P | P | - | P | - | P | P | P | P | P | PASS |
| dmd_distraction | gB-9 | gB_9_s2_20190307T162120 | P | P | - | P | - | W | P | P | P | P | WARN |
| dmd_distraction | gB-9 | gB_9_s3_20190307T162941 | P | P | - | P | - | P | W | W | P | P | WARN |
| nitymed_fl3d | P1042751_720 | drowsiness_P1042751_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1042756_720 | drowsiness_P1042756_720 | P | P | P | P | P | P | W | W | P | P | WARN |
| nitymed_fl3d | P1042757_720 | drowsiness_P1042757_720 | P | P | P | P | - | P | W | W | P | P | WARN |
| nitymed_fl3d | P1042762_720 | drowsiness_P1042762_720 | P | P | P | P | P | P | W | W | P | P | WARN |
| nitymed_fl3d | P1042767_720 | drowsiness_P1042767_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1042772_720 | drowsiness_P1042772_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1042777_720 | yawning_P1042777_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1042780_720 | yawning_P1042780_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1042787_720 | drowsiness_P1042787_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1042793_720 | drowsiness_P1042793_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1042797_720 | drowsiness_P1042797_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043066_720 | yawning_P1043066_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043067_720 | drowsiness_P1043067_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043068_720 | drowsiness_P1043068_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043075_720 | drowsiness_P1043075_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043076_720 | yawning_P1043076_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043078_720 | yawning_P1043078_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043079_720 | yawning_P1043079_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043080_720 | yawning_P1043080_720 | P | P | P | W | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043081_720 | yawning_P1043081_720 | P | P | P | P | P | W | W | P | P | P | WARN |
| nitymed_fl3d | P1043086_720 | yawning_P1043086_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043087_720 | yawning_P1043087_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043089_720 | drowsiness_P1043089_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043106_720 | drowsiness_P1043106_720 | P | P | P | P | W | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043115_720 | drowsiness_P1043115_720 | P | P | P | P | P | W | W | P | P | P | WARN |
| nitymed_fl3d | P1043116_720 | yawning_P1043116_720 | P | P | P | P | P | P | W | W | P | P | WARN |
| nitymed_fl3d | P1043117_720 | yawning_P1043117_720 | P | P | P | P | P | W | W | W | P | P | WARN |
| nitymed_fl3d | P1043118_720 | yawning_P1043118_720 | P | P | P | P | P | P | W | W | P | P | WARN |
| nitymed_fl3d | P1043119_720 | yawning_P1043119_720 | P | P | P | P | P | W | W | W | P | P | WARN |
| nitymed_fl3d | P1043120_720 | yawning_P1043120_720 | P | P | P | P | P | W | W | W | P | P | WARN |
| nitymed_fl3d | P1043121_720 | yawning_P1043121_720 | P | P | P | P | P | W | W | P | P | P | WARN |
| nitymed_fl3d | P1043122_720 | drowsiness_P1043122_720 | P | P | P | P | W | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043123_720 | yawning_P1043123_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043124_720 | yawning_P1043124_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043125_720 | yawning_P1043125_720 | P | P | P | P | P | W | W | P | P | P | WARN |
| nitymed_fl3d | P1043126_720 | yawning_P1043126_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043127_720 | yawning_P1043127_720 | P | P | P | P | P | W | W | P | P | P | WARN |
| nitymed_fl3d | P1043128_720 | yawning_P1043128_720 | P | P | P | P | P | W | W | P | P | P | WARN |
| nitymed_fl3d | P1043130_720 | yawning_P1043130_720 | P | P | P | P | P | W | W | W | P | P | WARN |
| nitymed_fl3d | P1043131_720 | yawning_P1043131_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043132_720 | yawning_P1043132_720 | P | P | P | P | P | P | W | W | P | P | WARN |
| nitymed_fl3d | P1043133_720 | yawning_P1043133_720 | P | P | P | P | P | P | W | W | P | P | WARN |
| nitymed_fl3d | P1043134_720 | yawning_P1043134_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| nitymed_fl3d | P1043135_720 | yawning_P1043135_720 | P | P | P | P | P | P | W | P | P | P | WARN |
| uta | 50 | 50_0 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 50 | 50_10 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 51 | 51_0 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 51 | 51_10 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 52 | 52_0 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 52 | 52_10 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 53 | 53_0 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 53 | 53_10 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 54 | 54_0 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 54 | 54_10 | - | - | - | - | - | P | W | P | P | - | WARN |
| uta | 56 | 56_0 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 56 | 56_10 | - | - | - | - | - | P | W | P | P | - | WARN |
| uta | 57 | 57_0 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 57 | 57_10 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 60 | 60_0 | - | - | - | - | - | P | P | P | P | - | PASS |
| uta | 60 | 60_10 | - | - | - | - | - | P | P | P | P | - | PASS |

## 系統性發現

- **系統性發現（frame offset）**：source_identity 重算發現 CSV 第 i 列＝影片第 i+d 幀，位移分布 {5: 78}（d=5：抽取器的 CameraManager 開檔時丟掉開頭 5 幀暖機）。loader 與 validator 已改用「標註幀號＝CSV 列號＋暖機（CameraManager.OPENCV_WARMUP_FRAMES 或 sidecar 的 warmup_frames_skipped）」對標籤；source_identity 會檢查實測位移＝loader 假設的暖機值。

## FAIL 清單（2 項）

- [dmd_distraction] **gA_1_s3_20190314T143108** · labels：distraction 標註檔沒有 gaze_on_road/not_looking_road 標註：loader 會整支跳過（不能默默標成 normal）
- [dmd_distraction] **gB_10_s3_20190312T104046** · source_identity：CSV 與影片重算不符：5 個樣本列 [219, 538, 1186, 1568, 1872]，在最合的位移 d=5 上 EAR／MAR 最大差 0.001163 > 0.001（CSV 不是從這支影片抽的，或抽取後被改過）

## WARN 清單（79 項）

- [dmd] **gB_10_s5_20190313T141728** · integrity：mixed extractor versions：此檔 18 欄，來源 dmd 裡多數是 16 欄（分布 {16: 13, 18: 3}）；其餘：sidecar 在、內容無重複、group key dmd-subject:gB-10
- [dmd] **gF_23_s5_20190311T101919** · integrity：mixed extractor versions：此檔 18 欄，來源 dmd 裡多數是 16 欄（分布 {16: 13, 18: 3}）；其餘：sidecar 在、內容無重複、group key dmd-subject:gF-23
- [dmd] **gZ_33_s5_20190404T150229** · integrity：mixed extractor versions：此檔 18 欄，來源 dmd 裡多數是 16 欄（分布 {16: 13, 18: 3}）；其餘：sidecar 在、內容無重複、group key dmd-subject:gZ-33
- [dmd_distraction] **gB_10_s1_20190311T152454** · availability：eye_available 0.59 WARN；mouth_available 0.96；face_found 1.00；fps 29.76；長度 215 秒
- [dmd_distraction] **gB_6_s1_20190311T135514** · reference：整片基準 open_eye_ear 0.362、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.330、MAR 0.115（MAR 比 2.31）；開頭 2 秒校正 MAR 是整片值的 2.3 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [dmd_distraction] **gB_7_s1_20190311T142201** · availability：eye_available 0.59 WARN；mouth_available 0.91；face_found 0.93；fps 29.76；長度 218 秒
- [dmd_distraction] **gB_9_s2_20190307T162120** · reference：整片基準 open_eye_ear 0.313、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.308、MAR 0.137（MAR 比 2.74）；開頭 2 秒校正 MAR 是整片值的 2.7 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [dmd_distraction] **gB_9_s3_20190307T162941** · availability：eye_available 0.54 WARN；mouth_available 0.95；face_found 0.96；fps 29.76；長度 55 秒
- [dmd_distraction] **gB_9_s3_20190307T162941** · labels：視窗 49（normal 48、inattention 1）、被標籤規則丟掉 0、變化點±3 窗內佔 14%；inattention 只有 1 窗 < 5 窗
- [nitymed_fl3d] **drowsiness_P1042751_720** · availability：eye_available 0.56 WARN；mouth_available 0.79；face_found 0.99；fps 25.00 不在 28–31 WARN；長度 128 秒
- [nitymed_fl3d] **drowsiness_P1042756_720** · availability：eye_available 0.47 WARN；mouth_available 0.93；face_found 0.93；fps 25.00 不在 28–31 WARN；長度 124 秒
- [nitymed_fl3d] **drowsiness_P1042756_720** · labels：視窗 97（normal 54、drowsiness 43）、被標籤規則丟掉 10、變化點±3 窗內佔 43%；yawning 只有 0 窗 < 5 窗
- [nitymed_fl3d] **drowsiness_P1042757_720** · availability：需人工裁定（可用率落在 FAIL 區間，但這項不自動排除）：eye_available 0.18 FAIL；mouth_available 0.97；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 146 秒
- [nitymed_fl3d] **drowsiness_P1042757_720** · labels：視窗 9（normal 9）、被標籤規則丟掉 0、變化點±3 窗內佔 0%；drowsiness 只有 0 窗 < 5 窗
- [nitymed_fl3d] **drowsiness_P1042762_720** · availability：eye_available 0.76；mouth_available 0.89；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 124 秒
- [nitymed_fl3d] **drowsiness_P1042762_720** · labels：視窗 253（normal 179、drowsiness 74）、被標籤規則丟掉 43、變化點±3 窗內佔 55%；yawning 只有 0 窗 < 5 窗
- [nitymed_fl3d] **drowsiness_P1042767_720** · availability：eye_available 0.80；mouth_available 0.96；face_found 0.97；fps 25.00 不在 28–31 WARN；長度 129 秒
- [nitymed_fl3d] **drowsiness_P1042772_720** · availability：eye_available 0.75；mouth_available 0.93；face_found 0.93；fps 25.00 不在 28–31 WARN；長度 124 秒
- [nitymed_fl3d] **yawning_P1042777_720** · availability：eye_available 0.70；mouth_available 0.84；face_found 0.93；fps 25.00 不在 28–31 WARN；長度 125 秒
- [nitymed_fl3d] **yawning_P1042780_720** · availability：eye_available 0.77；mouth_available 0.88；face_found 0.94；fps 25.00 不在 28–31 WARN；長度 41 秒
- [nitymed_fl3d] **drowsiness_P1042787_720** · availability：eye_available 0.73；mouth_available 0.78；face_found 0.94；fps 25.00 不在 28–31 WARN；長度 131 秒
- [nitymed_fl3d] **drowsiness_P1042793_720** · availability：eye_available 0.64；mouth_available 0.92；face_found 0.97；fps 25.00 不在 28–31 WARN；長度 126 秒
- [nitymed_fl3d] **drowsiness_P1042797_720** · availability：eye_available 0.68；mouth_available 0.88；face_found 0.99；fps 25.00 不在 28–31 WARN；長度 126 秒
- [nitymed_fl3d] **yawning_P1043066_720** · availability：eye_available 0.79；mouth_available 0.78；face_found 0.91；fps 25.00 不在 28–31 WARN；長度 29 秒
- [nitymed_fl3d] **drowsiness_P1043067_720** · availability：eye_available 0.78；mouth_available 0.78；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 131 秒
- [nitymed_fl3d] **drowsiness_P1043068_720** · availability：eye_available 0.78；mouth_available 0.80；face_found 0.98；fps 25.00 不在 28–31 WARN；長度 146 秒
- [nitymed_fl3d] **drowsiness_P1043075_720** · availability：eye_available 0.83；mouth_available 0.97；face_found 0.97；fps 25.00 不在 28–31 WARN；長度 131 秒
- [nitymed_fl3d] **yawning_P1043076_720** · availability：eye_available 0.95；mouth_available 0.98；face_found 0.98；fps 25.00 不在 28–31 WARN；長度 29 秒
- [nitymed_fl3d] **yawning_P1043078_720** · availability：eye_available 0.95；mouth_available 0.96；face_found 0.96；fps 25.00 不在 28–31 WARN；長度 23 秒
- [nitymed_fl3d] **yawning_P1043079_720** · availability：eye_available 0.92；mouth_available 0.98；face_found 0.98；fps 25.00 不在 28–31 WARN；長度 23 秒
- [nitymed_fl3d] **yawning_P1043080_720** · source_identity：可重算的樣本只有 2 個（其餘幀偵測到的臉數不是 1），無法比對
- [nitymed_fl3d] **yawning_P1043080_720** · availability：eye_available 0.89；mouth_available 0.94；face_found 0.94；fps 25.00 不在 28–31 WARN；長度 22 秒
- [nitymed_fl3d] **yawning_P1043081_720** · reference：整片基準 open_eye_ear 0.335、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.355、MAR 0.919（MAR 比 18.38）；開頭 2 秒校正 MAR 是整片值的 18.4 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043081_720** · availability：eye_available 0.94；mouth_available 0.99；face_found 0.99；fps 25.00 不在 28–31 WARN；長度 24 秒
- [nitymed_fl3d] **yawning_P1043086_720** · availability：eye_available 0.85；mouth_available 0.85；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 25 秒
- [nitymed_fl3d] **yawning_P1043087_720** · availability：eye_available 0.96；mouth_available 0.96；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 22 秒
- [nitymed_fl3d] **drowsiness_P1043089_720** · availability：eye_available 0.88；mouth_available 0.92；face_found 0.98；fps 25.00 不在 28–31 WARN；長度 125 秒
- [nitymed_fl3d] **drowsiness_P1043106_720** · label_vs_measure：EAR 閉眼/睜眼中位數比 0.53（閉眼 30 幀、睜眼 354 幀；<=0.5 PASS，<=0.7 WARN）WARN；MAR：無哈欠標註 N/A
- [nitymed_fl3d] **drowsiness_P1043106_720** · availability：eye_available 0.79；mouth_available 0.90；face_found 0.99；fps 25.00 不在 28–31 WARN；長度 124 秒
- [nitymed_fl3d] **drowsiness_P1043115_720** · reference：整片基準 open_eye_ear 0.352、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.336、MAR 0.195（MAR 比 3.90）；開頭 2 秒校正 MAR 是整片值的 3.9 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **drowsiness_P1043115_720** · availability：eye_available 0.90；mouth_available 0.99；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 122 秒
- [nitymed_fl3d] **yawning_P1043116_720** · availability：eye_available 0.77；mouth_available 0.95；face_found 0.98；fps 25.00 不在 28–31 WARN；長度 21 秒
- [nitymed_fl3d] **yawning_P1043116_720** · labels：視窗 27（normal 2、yawning 25）、被標籤規則丟掉 2、變化點±3 窗內佔 34%；normal 只有 2 窗 < 5 窗
- [nitymed_fl3d] **yawning_P1043117_720** · reference：整片基準 open_eye_ear 0.315、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.333、MAR 0.103（MAR 比 2.06）；開頭 2 秒校正 MAR 是整片值的 2.1 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043117_720** · availability：eye_available 1.00；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 19 秒
- [nitymed_fl3d] **yawning_P1043117_720** · labels：視窗 45（normal 3、yawning 42）、被標籤規則丟掉 7、變化點±3 窗內佔 42%；normal 只有 3 窗 < 5 窗
- [nitymed_fl3d] **yawning_P1043118_720** · availability：eye_available 0.84；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 21 秒
- [nitymed_fl3d] **yawning_P1043118_720** · labels：視窗 42（normal 3、yawning 39）、被標籤規則丟掉 8、變化點±3 窗內佔 52%；normal 只有 3 窗 < 5 窗
- [nitymed_fl3d] **yawning_P1043119_720** · reference：整片基準 open_eye_ear 0.313、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.307、MAR 0.406（MAR 比 8.12）；開頭 2 秒校正 MAR 是整片值的 8.1 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043119_720** · availability：eye_available 0.87；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 19 秒
- [nitymed_fl3d] **yawning_P1043119_720** · labels：視窗 36（normal 4、yawning 32）、被標籤規則丟掉 10、變化點±3 窗內佔 63%；normal 只有 4 窗 < 5 窗
- [nitymed_fl3d] **yawning_P1043120_720** · reference：整片基準 open_eye_ear 0.318、closed_mouth_mar 0.056；CSV 開頭校正值 EAR 0.298、MAR 0.308（MAR 比 5.46）；開頭 2 秒校正 MAR 是整片值的 5.5 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043120_720** · availability：eye_available 1.00；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 17 秒
- [nitymed_fl3d] **yawning_P1043120_720** · labels：視窗 36（normal 2、yawning 34）、被標籤規則丟掉 7、變化點±3 窗內佔 49%；normal 只有 2 窗 < 5 窗
- [nitymed_fl3d] **yawning_P1043121_720** · reference：整片基準 open_eye_ear 0.344、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.299、MAR 0.659（MAR 比 13.19）；開頭 2 秒校正 MAR 是整片值的 13.2 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043121_720** · availability：eye_available 0.93；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 24 秒
- [nitymed_fl3d] **drowsiness_P1043122_720** · label_vs_measure：EAR 閉眼/睜眼中位數比 0.51（閉眼 204 幀、睜眼 105 幀；<=0.5 PASS，<=0.7 WARN）WARN；MAR：無哈欠標註 N/A
- [nitymed_fl3d] **drowsiness_P1043122_720** · availability：eye_available 0.95；mouth_available 0.99；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 125 秒
- [nitymed_fl3d] **yawning_P1043123_720** · availability：eye_available 0.89；mouth_available 0.93；face_found 0.99；fps 25.00 不在 28–31 WARN；長度 25 秒
- [nitymed_fl3d] **yawning_P1043124_720** · availability：eye_available 0.98；mouth_available 0.98；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 24 秒
- [nitymed_fl3d] **yawning_P1043125_720** · reference：整片基準 open_eye_ear 0.249、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.206、MAR 0.189（MAR 比 3.78）；開頭 2 秒校正 MAR 是整片值的 3.8 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043125_720** · availability：eye_available 0.96；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 19 秒
- [nitymed_fl3d] **yawning_P1043126_720** · availability：eye_available 0.87；mouth_available 0.97；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 22 秒
- [nitymed_fl3d] **yawning_P1043127_720** · reference：整片基準 open_eye_ear 0.266、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.256、MAR 0.425（MAR 比 8.50）；開頭 2 秒校正 MAR 是整片值的 8.5 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043127_720** · availability：eye_available 0.83；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 19 秒
- [nitymed_fl3d] **yawning_P1043128_720** · reference：整片基準 open_eye_ear 0.271、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.229、MAR 0.438（MAR 比 8.76）；開頭 2 秒校正 MAR 是整片值的 8.8 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043128_720** · availability：eye_available 0.98；mouth_available 0.98；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 19 秒
- [nitymed_fl3d] **yawning_P1043130_720** · reference：整片基準 open_eye_ear 0.313、closed_mouth_mar 0.050；CSV 開頭校正值 EAR 0.318、MAR 0.353（MAR 比 7.06）；開頭 2 秒校正 MAR 是整片值的 7.1 倍 > 2（開頭即事件，嘴可能一開始就張著）
- [nitymed_fl3d] **yawning_P1043130_720** · availability：eye_available 0.98；mouth_available 0.98；face_found 0.98；fps 25.00 不在 28–31 WARN；長度 15 秒
- [nitymed_fl3d] **yawning_P1043130_720** · labels：視窗 32（yawning 32）、被標籤規則丟掉 4、變化點±3 窗內佔 17%；normal 只有 0 窗 < 5 窗
- [nitymed_fl3d] **yawning_P1043131_720** · availability：eye_available 0.96；mouth_available 0.96；face_found 0.96；fps 25.00 不在 28–31 WARN；長度 27 秒
- [nitymed_fl3d] **yawning_P1043132_720** · availability：eye_available 0.99；mouth_available 0.99；face_found 0.99；fps 25.00 不在 28–31 WARN；長度 28 秒
- [nitymed_fl3d] **yawning_P1043132_720** · labels：視窗 78（normal 23、yawning 55）、被標籤規則丟掉 8、變化點±3 窗內佔 37%；drowsiness 只有 0 窗 < 5 窗
- [nitymed_fl3d] **yawning_P1043133_720** · availability：eye_available 0.98；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 28 秒
- [nitymed_fl3d] **yawning_P1043133_720** · labels：視窗 77（normal 22、yawning 55）、被標籤規則丟掉 9、變化點±3 窗內佔 44%；drowsiness 只有 0 窗 < 5 窗
- [nitymed_fl3d] **yawning_P1043134_720** · availability：eye_available 1.00；mouth_available 1.00；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 25 秒
- [nitymed_fl3d] **yawning_P1043135_720** · availability：eye_available 0.91；mouth_available 0.99；face_found 0.99；fps 25.00 不在 28–31 WARN；長度 27 秒
- [uta] **54_10** · availability：需人工裁定（可用率落在 FAIL 區間，但這項不自動排除）：eye_available 0.05 FAIL；mouth_available 0.05 FAIL；face_found 1.00；fps 29.95；長度 632 秒
- [uta] **56_10** · availability：需人工裁定（可用率落在 FAIL 區間，但這項不自動排除）：eye_available 0.36 FAIL；mouth_available 0.36 FAIL；face_found 1.00；fps 29.97；長度 626 秒

## 需人工裁定（3 筆）

label_vs_measure 或 availability 落在 FAIL 區間（或 loader 的 EAR／MAR 比值未過，現在只記錄）；這些**不由驗證自動排除**，請看 contact sheet／影像對齊結果後，把決定寫進 `ml/reports/validation_review.json`。

- [nitymed_fl3d] **drowsiness_P1042757_720**：availability: 需人工裁定（可用率落在 FAIL 區間，但這項不自動排除）：eye_available 0.18 FAIL；mouth_available 0.97；face_found 1.00；fps 25.00 不在 28–31 WARN；長度 146 秒
- [uta] **54_10**：availability: 需人工裁定（可用率落在 FAIL 區間，但這項不自動排除）：eye_available 0.05 FAIL；mouth_available 0.05 FAIL；face_found 1.00；fps 29.95；長度 632 秒
- [uta] **56_10**：availability: 需人工裁定（可用率落在 FAIL 區間，但這項不自動排除）：eye_available 0.36 FAIL；mouth_available 0.36 FAIL；face_found 1.00；fps 29.97；長度 626 秒

## FL3D 官方 holdout 名單（驗證當下是否可評估）

| video | 有特徵 CSV | 驗證總評 | 會被評估 | 說明 |
|---|---|---|---|---|
| P1042762_720 | 是 | WARN | 是 | 可評估 |
| P1042780_720 | 是 | WARN | 是 | 可評估 |
| P1043081_720 | 是 | WARN | 是 | 可評估 |
| P1043086_720 | 是 | WARN | 是 | 可評估 |
| P1043106_720 | 是 | WARN | 是 | 可評估 |

## 數字定義

- 「視窗」＝重取樣成 30 fps、跳過每支前 65 幀、90 幀視窗／stride 8、通過可信濾除（window_is_trustworthy）且被標籤規則保留的視窗；被標籤規則丟掉的不計（另列於各檢查理由）。
- 標籤規則與訓練同一套（multi_dataset：DMD 先哈欠幀>=15 再閉眼最長連續>=15；distraction 看 not_looking_road>=15；FL3D window_label_fl3d；UTA 整段標籤）。
- 基準（reference）＝整片可信幀的 EAR 第 80／MAR 第 20 百分位（whole）；CSV 開頭校正值（first2s）只用來對照，上車端實際用 first2s。
- 比值門檻：EAR 閉眼/睜眼 <=0.5 PASS、<=0.7 WARN；MAR 哈欠/清醒 >=2 PASS、>=1.5 WARN。幀數容許差 <=10。可用率 >=0.6 PASS、0.4–0.6 WARN、<0.4 FAIL；fps 28–31；長度 >=10 秒。
- 影像對齊：每支 FL3D 抽 5 張 frame<N>.jpg（臉部裁切），對影片第 N-3..N+3 幀做 matchTemplate，各位移相似度跨張平均，最佳位移必須是 0。
- 本次 contact sheet：有產生；每張 sheet 頂端印影片實體檔名、標註檔名與 uri、各總幀數（沒有的欄位印 N/A）。

## 統計：視窗數（各來源、各類別）

all＝所有錄影；trainable＝排除 FAIL 之後（訓練實際會用的）。

| 範圍 | 來源 | normal | drowsiness | yawning | inattention | 合計 |
|---|---|---|---|---|---|---|
| all | dmd | 5739 | 1848 | 1318 | 0 | 8905 |
| all | dmd_distraction | 7876 | 0 | 0 | 2666 | 10542 |
| all | nitymed_fl3d | 2021 | 1508 | 1172 | 0 | 4701 |
| all | uta | 16104 | 13909 | 0 | 0 | 30013 |
| trainable | dmd | 5739 | 1848 | 1318 | 0 | 8905 |
| trainable | dmd_distraction | 7780 | 0 | 0 | 2641 | 10421 |
| trainable | nitymed_fl3d | 2021 | 1508 | 1172 | 0 | 4701 |
| trainable | uta | 16104 | 13909 | 0 | 0 | 30013 |

## 目視 contact sheet（79 張，需人工檢查）

- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gA_1_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gA_5_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gB_10_s5_20190312T103520.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gB_10_s5_20190313T141728.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gB_6_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gB_7_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gB_9_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gC_13_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gC_14_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gE_29_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gF_23_s5_20190311T101919.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gF_23_s5_20190314T134953.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gZ_33_s5_20190404T092907.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gZ_33_s5_20190404T150229.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gZ_36_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd/gZ_37_s5.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gA_1_s1_20190308T093115.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gA_1_s2_20190308T092103.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gA_1_s3_20190314T143108.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gA_5_s1_20190308T105700.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gA_5_s2_20190308T104646.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gA_5_s3_20190313T091035.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_10_s1_20190311T152454.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_10_s2_20190311T151521.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_10_s3_20190312T104046.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_10_s3_20190313T142240.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_6_s1_20190311T135514.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_6_s2_20190311T134614.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_6_s3_20190313T134102.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_7_s1_20190311T142201.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_7_s2_20190311T141225.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_7_s3_20190313T135954.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_9_s1_20190307T163624.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_9_s2_20190307T162120.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/dmd_distraction/gB_9_s3_20190307T162941.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042751_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042756_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042757_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042762_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042767_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042772_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1042777_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1042780_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042787_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042793_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1042797_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043066_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1043067_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1043068_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1043075_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043076_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043078_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043079_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043080_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043081_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043086_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043087_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1043089_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1043106_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1043115_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043116_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043117_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043118_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043119_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043120_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043121_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/drowsiness_P1043122_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043123_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043124_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043125_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043126_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043127_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043128_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043130_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043131_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043132_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043133_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043134_720.png`
- `/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1/ml/reports/validation_sheets/nitymed_fl3d/yawning_P1043135_720.png`
