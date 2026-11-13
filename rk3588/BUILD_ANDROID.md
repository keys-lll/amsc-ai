# GitHub Actions APK

Actions → Build Android APK → Run workflow。
backend_url 填 RK3588 的地址，例如 http://192.168.1.50:5001/。
留空時使用 Repository variable BRAIN2_BASE_URL；兩者都未設定時使用 Android 模擬器地址 http://10.0.2.2:5001/。
Android 相機影像傳到同一主機的 5002 埠。

建置完成後進入該次 Actions，在 Artifacts 下載 amsc-ai-debug-*，解壓後安裝 app-debug.apk。
這是 Debug APK，不是商店發佈版本。若相機需要授權，請在 App 中按開啟相機。

Google Maps 可選：Settings → Secrets and variables → Actions → Secrets 設定 MAPS_API_KEY。
未設定時仍可編譯，但地圖功能沒有有效金鑰。
local.properties 由 Actions 產生，不上傳版本控制或 artifacts。APK 中的 Maps API key 可被讀取，應在 Google Cloud 限制 Android 套件與簽章。
APK 與測試報告保留 14／7 天。模型檔案不會打包進 Android APK，LLM 在 RK3588 執行。
