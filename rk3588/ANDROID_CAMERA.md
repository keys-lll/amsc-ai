# Android 攝影機 → RK3588

App 新增前鏡頭取像。按右上角「相機未啟用 · 開啟」，授權相機後開始傳送；按「停止」停止取像。
離開 App 相機隨 Activity lifecycle 暫停，回到前景恢復。未新增錄影或磁碟影像儲存。
CameraX 請求 640×480，JPEG 品質 80，最多約 15 FPS（實際由網路與處理速度決定）。
以裝置旋轉資訊校正影像，不做前鏡頭鏡像翻轉。

資料流：Android 前鏡頭 → HTTP JPEG → RK3588 brain1（原 MediaPipe 和疲勞邏輯）→ brain2 → Android。
本次沒有把影像送給 Qwen；Qwen 的問答介面保持文字輸入。

## 設定

在 hmi/local.properties 設定：

```properties
BRAIN2_BASE_URL=http://你的RK3588區網IP:5001/
```

重新編譯安裝 App。相機傳送目標沿用同一主機，連接埠固定為 5002：`http://板子IP:5002/camera/frame`。
目前要求 brain1、brain2 位於同一主機。App 和板子需可直接透過區網互通。

在 RK3588 原有的 brain1 Python 環境啟動：

```bash
cd ~/amsc-hackathon-cabin-ai/brain1
python main.py --camera-backend android
```

預設後端也已改成 android。等待 App 送影像時不會開啟板端 USB 攝影機。
如有防火牆，請僅允許可信區網存取 5001 與 5002。相機傳輸無驗證且使用 HTTP，請勿對外開放。
接收端只保存最新一幀，每幀最多處理一次，超過一秒的幀丟棄；暫時沒有影像時等待，不沿用舊畫面。

其他啟動步驟（LLM 服務、brain2、BGE-M3）維持原樣。
要測試原本 USB 相機可用 `python main.py --camera-backend opencv`。

## 驗證範圍

Python 接收端已測試 JPEG 解碼、只取最新幀、不重複舊幀、拒絕無效 JPEG、過期影像及關閉清理。
本機未備妥此專案要求的 Gradle／Android SDK 建置環境；尚未完成 APK 編譯、實機權限／旋轉／生命週期與實際傳輸 FPS 驗證。
傳輸幀率可能影響疲勞判斷效果，需在實機重測閉眼與哈欠事件。
