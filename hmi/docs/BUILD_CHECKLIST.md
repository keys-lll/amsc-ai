# HMI 從零建置清單（BUILD_CHECKLIST）

> 目標：把 `hmi/` 資料夾複製到一台**全新的學校桌機**，只照這份清單做，就能編譯、連上判斷端（brain2）、跑完 demo。
> 一次做一步，做完在 `[ ]` 打勾。卡住就跳到最後一節「常見錯誤對照表」。
>
> 比喻：這是「第一次上電測試」的檢查表——先確認電源（環境）、再接線（local.properties）、再開機（判斷端）、最後才按下啟動鈕（Run）。
>
> 名詞：**判斷端** ＝ 判斷端（brain2，Flask 伺服器，port 5001）；**HMI** ＝ 這個 Android App；**模擬器** ＝ Android Studio 裡的虛擬平板（Emulator / AVD）。

指令標示：`(桌機終端機)` ＝ Windows 的 PowerShell 或 Mac/Linux 的終端機；`(AS)` ＝ Android Studio 裡操作。

---

## 0. 先決定判斷端放哪、並提前一天檢查桌機

### 0-0 拓樸（topology）：判斷端（brain2）跑在哪一台？

> 比喻：App 是遙控器，判斷端是被遙控的機器；遙控器要知道機器的「門牌」。門牌取決於機器放哪。

| | **B（預設）判斷端留在 Mac** | **A 整套都搬到桌機** |
|---|---|---|
| 放哪 | brain1（攝影機）＋brain2＋Ollama 都在 **Mac**（攝影機與本地模型本來就在那） | 整個主 repo 複製到桌機，桌機自己跑 brain2、Ollama |
| 桌機要帶什麼 | **只要 `hmi/`**；桌機只跑 Android Studio 與模擬器 | **整個 repo**（不只 `hmi/`）＋Python 3＋`pip install -r requirements.txt`＋Ollama＋兩個模型（`gemma4:e2b`、`bge-m3`）＋`.env` |
| `BRAIN2_BASE_URL`（模擬器或平板都一樣） | `http://<Mac 的區網 IP>:5001/` | 模擬器 `http://10.0.2.2:5001/`；真平板 `http://<桌機區網 IP>:5001/` |
| 網路條件 | Mac、桌機（與平板）要在**同一個 Wi-Fi／網段**，且 Mac 防火牆允許 5001 | 桌機與平板同一 Wi-Fi |
| preflight 怎麼檢查 | 直接連你填的網址，並印出「假設拓樸 B」 | 把 `10.0.2.2` 換成 `127.0.0.1` 檢查，並印出「假設拓樸 A」 |

**注意：拓樸 B 模擬器不能填 `10.0.2.2`**——那是「跑模擬器那台桌機自己」，不是 Mac。Mac 的 IP 在 Mac 上用 `ipconfig getifaddr en0` 查。
**學校 Wi-Fi 常有「客戶端隔離」（Client Isolation），兩台電腦互相連不到**：備案是兩台都連同一支**手機熱點**（或自帶小路由器），用熱點上的 IP。

### 0-1 提前一天：檢查 Android Studio 版本（沒有退路，要先查）

- [ ] 0-1-1 **demo 前一天**到那台桌機：Android Studio → Help → About，記下版本。
- [ ] 0-1-2 本專案用 **AGP 9.3.2／Gradle 9.5.0／Kotlin 2.2.10**。對照 Google 的相容表（網址：`developer.android.com/build/releases/gradle-plugin`，頁面裡的「Android Studio and Android Gradle plugin compatibility」表），**Android Studio 至少要 Quail 2（2026.1.2）**，Quail 3（2026.1.3）也可以（2026-10-03 查 Google 相容表：這兩版支援 AGP 7.1–9.3；AGP 9.3 另需 Gradle ≥ 9.5.0、JDK ≥ 17、SDK Build Tools ≥ 36.0.0）。比 Quail 2 舊就要升級。
- [ ] 0-1-3 版本不夠時，Sync 會報「This version of Android Studio is not compatible with AGP 9.3.2」，**只能升級 Android Studio 本身**（按 Update 不一定有用，學校電腦常被管控）。
- [ ] 0-1-4 **沒有管理員權限怎麼辦**：到 developer.android.com/studio 下載 **zip 版（Windows 64-bit ZIP / 免安裝壓縮檔）**，解壓到自己的使用者資料夾（例如 `C:\Users\你\tools\android-studio`），直接執行裡面的 `bin\studio64.exe`，不需要管理員權限。SDK 也會裝在使用者資料夾。
- [ ] 0-1-5 **不要想把專案降到 AGP 8**：專案用了 `compileSdk { release(36) { minorApiLevel = 1 } }`、內建 Kotlin、Gradle 9.5 等新寫法，降版要連帶改很多地方，這裡不支援。版本實在不行就**改用自己的筆電**。
- [ ] 0-1-6 同一天順便確認：桌機能連外網（Sync 要下載 Gradle、AGP、SDK 36.1、JDK 21）、有沒有擋 `foojay.io`／`services.gradle.org`／`dl.google.com`；被擋就設 Proxy 或改用手機熱點。

## 0b. 桌機需求（環境細節）

- [ ] 0-1 **Android Studio**：版本檢查見上一節 0-1-1～0-1-6（要提前一天做）。
- [ ] 0-2 **JDK**：需要 **JDK 21**（`gradle/gradle-daemon-jvm.properties` 指定）。Android Studio 內建的 JetBrains Runtime（JBR）就是 21，**不用另外裝**。
  確認方式 (AS)：Settings → Build, Execution, Deployment → Build Tools → Gradle → **Gradle JDK** 選 `jbr-21`（或 Embedded JDK）。
  （沒選對時 Gradle 會透過 foojay 自動下載 JDK 21，需要網路；學校網路擋的話就手動選 jbr-21。）
- [ ] 0-3 **SDK 平台與工具**：(AS) Settings → Languages & Frameworks → Android SDK
  - SDK Platforms 分頁：勾 **Android 16（API 36，專案寫的是 `compileSdk = release(36) { minorApiLevel = 1 }`，即 API 36.1）**。Sync 時若報 `Failed to find target ... android-36.1`，點錯誤訊息裡的 **Install missing SDK package** 即可。
  - SDK Tools 分頁：勾 **Android SDK Build-Tools**（版本不用手選，Gradle 會要什麼裝什麼，Sync 時會自動下載）、**Android Emulator**、**Android SDK Platform-Tools**。
- [ ] 0-4 **判斷端用的軟體**（桌機要同時跑判斷端時才需要）：Python 3、Ollama（見第 4 節）。
- [ ] 0-5 **網路**：第一次 Sync 要下載很多東西（Gradle、AGP、函式庫），**需要能連外網**。學校若有 Proxy，設在 Settings → HTTP Proxy。

---

## 1. 複製與開啟專案

- [ ] 1-1 把 `hmi/` 資料夾複製到桌機（**拓樸 A 要複製整個 repo**，見 0-0）（USB／雲端硬碟皆可），路徑**不要含中文或空格最好**（例：`C:\work\hmi`）。
  不需要複製 `hmi/.gradle`、`hmi/build`、`hmi/app/build`（有的話刪掉不影響）。**`local.properties` 不要從別台電腦複製**（裡面的 `sdk.dir` 是那台的路徑，下一節會重新產生）。
- [ ] 1-2 (AS) File → Open → 選 **`hmi` 資料夾本身**（裡面看得到 `settings.gradle.kts` 那層）→ 信任專案（Trust Project）。
- [ ] 1-3 等右下角進度條跑完。第一次 Sync 要幾分鐘到十幾分鐘是正常的。
- [ ] 1-4 預期：Build 面板顯示 **BUILD SUCCESSFUL**，沒有紅字。（失敗 → 第 9 節；secrets plugin 相關錯誤見 9-A。）

---

## 2. 設定 `local.properties`（兩個鍵）

> 比喻：`local.properties` 是這台電腦的「私人鑰匙圈」，只放在這台、不進 git；程式裡只寫鑰匙孔 `${MAPS_API_KEY}`，編譯時才把鑰匙插進去。
> **金鑰絕不貼到聊天、不 commit、不寫進程式碼。**

- [ ] 2-1 用文字編輯器打開 `hmi/local.properties`（第 1-2 步 Sync 後 Android Studio 會自動建立，內含 `sdk.dir=...` 一行；**這行不要動**）。若檔案不存在就自己新建。
- [ ] 2-2 在檔案最後加這兩行（**等號兩邊不要有空白、不要加引號**）：

```properties
MAPS_API_KEY=你的GoogleMaps金鑰
BRAIN2_BASE_URL=http://10.0.2.2:5001/
```

（上例的 `10.0.2.2` 只適用拓樸 A；預設拓樸 B 請改填 `http://<Mac 區網 IP>:5001/`，見 0-0。）

| 鍵 | 填什麼 | 沒填會怎樣 |
|---|---|---|
| `MAPS_API_KEY` | Google Cloud Console 啟用 **Maps SDK for Android** 後建立的金鑰 | 退回 `MISSING_KEY`：能編譯能跑，但**地圖灰屏** |
| `BRAIN2_BASE_URL` | 模擬器：`http://10.0.2.2:5001/`；真平板：`http://<桌機區網IP>:5001/`（見第 5 節）。**結尾要有 `/`** | 退回模擬器預設 `http://10.0.2.2:5001/` |

- [ ] 2-3 （選）想讓警示前多唸一個來源短字（「雲端，」「本地，」）：再加一行 `SPEAK_SOURCE_CUE=true`。不加＝關（預設）。
- [ ] 2-4 **改了 `local.properties` 一定要重新 Sync、重新編譯安裝**（值是編譯時寫進 App 的，不是執行時讀的）：(AS) File → Sync Project with Gradle Files，再按 Run。
- [ ] 2-5 不要修改 `local.defaults.properties`（它是「沒填時的預設值」，會進 git）。

---

## 3. 準備裝置：模擬器或真平板

### 3A 模擬器（推薦先用這個）

- [ ] 3A-1 (AS) Device Manager → Create Device → 選一台**平板**（Pixel Tablet 之類）。
- [ ] 3A-2 系統映像（System Image）請選**有 Play Store 圖示**的版本（Target 欄寫 *Google Play*）。
  **不要選純 AOSP，也不要只選 Google APIs（沒有 Play Store）**：沒有 Play Store 就沒有 Google 地圖 App，導航那段會失敗。
- [ ] 3A-3 啟動模擬器後，**開 Play Store 登入一個 Google 帳號**（任何帳號都行，demo 可用團隊共用帳號）。導航用的 Google 地圖 App 需要登入／同意條款才會正常開啟導航。
- [ ] 3A-4 打開模擬器裡的 **Google 地圖 App 手動開一次**，同意條款、略過登入提示；之後 HMI 呼叫導航才不會被擋在歡迎畫面。
- [ ] 3A-5 模擬器麥克風：模擬器右側「…」→ Microphone → 開啟 **Virtual microphone uses host audio input**（用桌機的麥克風）；桌機本身要有麥克風，且作業系統允許 Android Studio／模擬器使用麥克風（Windows：設定 → 隱私權 → 麥克風）。
- [ ] 3A-6 模擬器位置：「…」→ Location → 搜尋或輸入座標 → **Set location**（GPS 燈才會亮、地圖才會有車輛圖釘）。
- [ ] 3A-7 `BRAIN2_BASE_URL`：拓樸 A（判斷端在這台桌機）維持 `http://10.0.2.2:5001/`（`10.0.2.2` 是模擬器眼中的「桌機本機」）；**拓樸 B（預設，判斷端在 Mac）填 `http://<Mac 區網 IP>:5001/`**。

### 3B 真平板

- [ ] 3B-1 平板開啟「開發人員選項」→ **USB 偵錯**，用 USB 接桌機，平板上按「允許這部電腦偵錯」。
- [ ] 3B-2 平板安裝 **Google 地圖** 並登入（導航用）。
- [ ] 3B-3 平板與桌機要在**同一個 Wi-Fi／同一個區網**。**學校 Wi-Fi 常有「客戶端隔離」（Client Isolation），平板連不到桌機**——這種情況改用「手機熱點」或自帶的小路由器，讓兩台都連上它。
- [ ] 3B-4 查桌機區網 IP（見第 5 節），填進 `local.properties` 的 `BRAIN2_BASE_URL`，**重新 Sync 與 Run**。
- [ ] 3B-5 桌機防火牆要允許 **5001** 埠進入（Windows 第一次跑 Python 會跳防火牆視窗，請按「允許」；選到「專用網路」）。

**模擬器 vs 真平板的 `BRAIN2_BASE_URL` 一覽：**

| 裝置 | 填什麼 | 常見錯誤 |
|---|---|---|
| 模擬器 | `http://10.0.2.2:5001/` | 填成桌機區網 IP（其實也通，但換網路就壞）；填成 `localhost`（會連到模擬器自己，**不通**） |
| 真平板 | `http://192.168.x.x:5001/`（判斷端那台的區網 IP） | 填成 `10.0.2.2`（**只對模擬器有效**）；兩台不在同一網路 |
| 拓樸 B 的模擬器 | `http://<Mac 區網 IP>:5001/`（見 0-0） | 照拓樸 A 填 `10.0.2.2` → 連到桌機自己，一定連不到 |

---

## 4. 啟動判斷端（brain2）— 要在 App 之前

> **拓樸 B（預設）：以下步驟在 Mac 上做**（Mac 上通常早就裝好了），桌機只需要知道 Mac 的 IP。**拓樸 A：在桌機上做。**下面指令裡的 `127.0.0.1` 是「在跑判斷端的那台機器上」自己測自己；從別台機器測要換成那台的區網 IP。

> 比喻：先開中間層（判斷端），再開人機介面（App）。順序反了也能補救，但 App 會顯示「AI 連線異常」直到判斷端起來。

- [ ] 4-1 (桌機終端機) 進入**主專案根目錄**（有 `requirements.txt` 與 `brain2/` 的那層，不是 `hmi/`）：

```bash
cd <主專案根目錄>
```

- [ ] 4-2 第一次要裝套件（之後免）：

```bash
pip install -r requirements.txt
```

- [ ] 4-3 Ollama 模型（本地 AI，第一次要下載；沒開 Ollama 也能跑，只是「本地 AI」燈會是紅的、本地回答用範本）：

```bash
ollama pull gemma4:e2b
ollama pull bge-m3
```

- [ ] 4-4 （選）雲端加值：複製 `.env.example` 成 `.env`，填 `GEMINI_API_KEY`。沒填＝只有本地 AI 與範本，「雲端」燈為黃，**demo 的「雲端/離線切換」就展示不出來**。
- [ ] 4-5 啟動：

```bash
python -m brain2.app
```

- [ ] 4-6 預期畫面出現 `Running on http://<你的IP>:5001`。**記下這個 IP**。
- [ ] 4-7 另開一個終端機（在判斷端那台）確認活著；**拓樸 B 還要在桌機的瀏覽器開 `http://<Mac IP>:5001/status`，看得到 JSON 才算兩台通了**：

```bash
curl http://127.0.0.1:5001/status
```

預期回一包 JSON，裡面有 `"has_alert"`。（Windows 沒有 curl 可用瀏覽器開 `http://127.0.0.1:5001/status`。）

---

## 5. 查判斷端那台的區網 IP（拓樸 B 與真平板必做）

> 拓樸 B：要查的是 **Mac** 的 IP（在 Mac 上做 5-2）；拓樸 A 的真平板：查桌機的 IP。

- [ ] 5-1 **Windows**：命令提示字元輸入 `ipconfig`，找正在用的網卡（Wi-Fi 或乙太網路）的 **IPv4 位址**，例如 `192.168.1.23`。
- [ ] 5-2 **macOS**：`ipconfig getifaddr en0`（Wi-Fi；乙太網路試 `en1`）。**Linux**：`hostname -I`。
- [ ] 5-3 組出網址：`http://<那個IP>:5001/`，填入 `local.properties`。
- [ ] 5-4 在**平板的瀏覽器**打開 `http://<那個IP>:5001/status`，看得到 JSON 才算網路通了（比在 App 裡除錯快很多）。

---

## 6. 前置檢查腳本（preflight）

腳本會檢查 `local.properties`、印出判斷端網址、試著 `curl <BASE_URL>status`、提示下一步；**不改檔案、不印出金鑰**。

- [ ] 6-1 (桌機終端機，在 `hmi` 資料夾) **macOS / Linux**：

```bash
bash scripts/preflight.sh
```

**Windows (PowerShell)**：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\preflight.ps1
```

- [ ] 6-2 預期最後一行 `結果：0 個錯誤`。有 `[錯誤]` 就照它列的做法修，再重跑。`[注意]` 可以先不管（例如沒設 Maps 金鑰）。
- [ ] 6-3 腳本會印出它假設的拓樸：網址是 `10.0.2.2` ＝ 拓樸 A（改連 `127.0.0.1` 檢查，因為桌機看不到那個別名）；其他網址 ＝ 拓樸 B（原封不動連）。印出的拓樸和你的實際情況不同，就是 `BRAIN2_BASE_URL` 填錯了。
- [ ] 6-4 `local.properties` 任何 `KEY=` 後面沒有值都會被報錯（會讓編譯失敗）；不想設就整行刪掉，會退回預設值。
- [ ] 6-5 demo 用的幕後按鈕腳本 `scripts/demo_events.sh`／`demo_events.ps1`（drowsy／yawn／end／wait／reset／status）用法見 `DEMO_SCRIPT.md`。

---

## 7. 權限與語音

- [ ] 7-1 **第一次啟動 App** 會跳出位置與麥克風權限視窗，**兩個都按「允許」**（位置選「使用應用程式時」即可）。
  不小心按到拒絕：系統設定 → 應用程式 → DriverHMI → 權限 → 手動開。
- [ ] 7-2 **中文語音包（TTS）**：系統設定 → 系統 → 語言與輸入 → 文字轉語音輸出（Text-to-speech output）→ 引擎設為 **Google 文字轉語音** → 語言安裝 **中文（台灣）**。沒裝＝警示無聲，畫面會寫「語音播放尚未就緒」。
- [ ] 7-3 **語音辨識（STT）**：需要 Google App（模擬器用 Play Store 映像就有）。設定 → 語言 要有**中文（台灣）**，且語音辨識需要網路。
- [ ] 7-3b **離線語音辨識包（斷網段落必做）**：App 辨識時一律帶 `EXTRA_PREFER_OFFLINE=true`（偏好離線，沒有離線包才退回線上）。要讓斷網也聽得懂：設定 → 語言與輸入 → 螢幕鍵盤 → Gboard → 語音輸入（或 Google App → 設定 → 語音 → 離線語音辨識）→ 下載 **中文（台灣）**。沒下載＝斷網時辨識失敗，畫面會提示「請改用下方文字框輸入」，駕駛打字後按「送出」走同一條流程（備案，不是故障）。
- [ ] 7-3c **螢幕不熄**：App 在前景時螢幕保持亮（`FLAG_KEEP_SCREEN_ON`）。驗證：把平板「螢幕timeout」設最短（15 秒），開著 App 等 1 分鐘，螢幕應仍亮著；切到別的 App 後才會照系統設定熄屏。
- [ ] 7-4 **本 App 在背景時不能用麥克風**（Android 11+ 規定）：導航開啟後 Google 地圖在前景，駕駛要先切回本 App 再按 🎤。

---

## 7b. 切到 Google 地圖後要驗證的事（導航中本 App 在背景）

> 背景：駕駛說「好」後 App 會開 Google 地圖導航，**本 App 退到背景**。三件事在背景會不會繼續，Android 版本與機型行為不同，**必須在真平板／模擬器實測，不能憑想像**。每項都先準備好：判斷端已開（第 4 節）、App 前景、Logcat 過濾 `driverhmi`（AS 底部 Logcat）。

### 7b-1 狀態輪詢（每秒打 `/status`）在背景是否持續

- [ ] 1. 先在 App 前景確認連線面板「判斷端」綠燈。
- [ ] 2. 桌機（判斷端那台）開一個終端機看判斷端的請求紀錄（`/status` 被打的次數會持續出現在 stdout／uvicorn 日誌）；沒有日誌就改用第 3 步的畫面法。
- [ ] 3. 對 App 說「帶我去台北車站」並回答「好」→ Google 地圖開啟（本 App 已在背景）。
- [ ] 4. 等 30 秒，**觀察判斷端日誌：`GET /status` 是否仍每秒一筆**。
  - 預期 A（理想）：持續 → 背景輪詢正常。
  - 預期 B：停了 → 記下「停在第幾秒」；這代表背景警示要靠別的機制（見 7b-2 的結論欄）。
- [ ] 5. 在桌機打一個 urgent 事件（`scripts/demo_events.sh`，指令見 DEMO_SCRIPT）→ 切回本 App，**畫面應立刻顯示最新警示**（即使背景期間沒輪詢，回前景後 1～2 秒內要追上）。
- [ ] 6. 結果填表：背景輪詢 ［持續／停止，約 ___ 秒後］。

### 7b-2 背景 TTS（警示語音）能不能唸

- [ ] 1. 同 7b-1 步驟 3，讓 Google 地圖在前景導航中。
- [ ] 2. 桌機送 urgent 事件（同上）。
- [ ] 3. **用耳朵聽：Google 地圖在前景時，本 App 有沒有唸出警示？** 同時注意：Google 地圖的導航語音（「前方右轉」）與本 App 的警示會不會**互相蓋掉**（TTS 各自獨立，Android 音訊焦點可能讓導航語音降音量）。
  - 預期 A：警示能唸、導航語音暫時降音量 → 可接受。
  - 預期 B：完全沒唸（背景輪詢停了所致，對照 7b-1）→ 導航中只有回到本 App 才有警示。**Demo 腳本要避開「導航中等警示」**，或在腳本上寫明先切回本 App。
- [ ] 4. 結果填表：背景 TTS ［能唸／不能唸］；與導航語音 ［不互蓋／互蓋］。

### 7b-3 背景麥克風限制（Android 11+）

- [ ] 1. Google 地圖在前景時，桌機送 urgent 事件（若 7b-2 結果是背景能唸）。警示唸完後 App 會自動聆聽（「請問您還好嗎？」之後）。
- [ ] 2. **預期：背景時辨識會失敗（Android 11+ 禁止背景 App 使用麥克風）**，畫面（切回來看）會是「無法讀取麥克風音訊」或「沒有辨識到內容」，流程最後回待機。這是系統規定，不是 bug。
- [ ] 3. 切回本 App（點最近使用 App 或導航列返回）→ 按 🎤，**應能正常聆聽**；再口說「取消導航」「換去台中車站」等驗證。
- [ ] 4. 備案驗證：背景辨識失敗時，切回本 App 用**文字框打字**「我很累」送出 → 應走 `/respond` 並唸出回覆（也驗證必修1 的文字備案）。
- [ ] 5. 結果填表：背景麥克風 ［被擋／可用］；Demo 決定：［導航後駕駛要先切回本 App 再說話／其他］。

### 7b-4 其他導航回來的檢查

- [ ] 導航中 App 右上「取消導航」大按鈕仍在；按下後回到前景，Google 地圖仍在背景繼續導航（App 不能關別人的 App，這是預期）。
- [ ] 螢幕保持亮：導航 10 分鐘內，切回本 App 螢幕未熄（7-3c）。

---

## 8. 單元測試與第一次 Run

- [ ] 8-1 單元測試（不需要模擬器）：(AS) 在左側 Project 視圖展開 `app/src/test/java` → 右鍵 `com.example.driverhmi` → **Run 'Tests in com.example.driverhmi'**；
  或 (AS 內建 Terminal，在 `hmi` 資料夾；Windows 用 `gradlew.bat`)：

```bash
./gradlew :app:testDebugUnitTest
```

- [ ] 8-2 預期：`VoiceFlowTest`、`ApiContractTest`、`ContractDisplayTest`、`NavigationHelperTest`、`FatigueLevelTest`、`ExampleUnitTest` 全綠，結尾 `BUILD SUCCESSFUL`。
- [ ] 8-3 (AS) 上方裝置下拉選你的模擬器／平板 → 按綠色 **Run ▶**。
- [ ] 8-4 預期：App 開啟，頂端**連線面板六顆燈**（判斷端／視覺偵測／雲端／本地 AI／GPS／網路）。
  判斷端有開時：「判斷端」綠、「本地 AI」綠（Ollama 有開）；「視覺偵測」灰（沒開視覺端＝正常）；GPS 設定位置後綠。
- [ ] 8-4b 疲勞儀表等級文字（桌機驗證，視覺端開著＋視覺端有鏡頭）：閉眼 3 秒時儀表衝紅並顯示「很睏」；約 1 分鐘後回綠並顯示「清醒」；開車前 60 秒內儀表只會在事件發生時上升（沒事件不亂跳）。
- [ ] 8-4c 疲勞儀表「未偵測」灰色（桌機驗證，安全項）：(1) 關掉視覺端（brain1），6 秒內儀表變灰、數字「--」、文字「未偵測」；(2) 關掉判斷端（brain2），儀表同樣變灰；(3) 兩端恢復後儀表回到正常顏色與數字。
- [ ] 8-4d 疲勞儀表「計算中」灰色（桌機驗證）：視覺端剛啟動、校正完的前 60 秒，儀表顯示灰色「計算中」、數字「--」；60 秒後才出現顏色與數字。（關掉視覺端時仍是「未偵測」，不可用優先於計算中。）
- [ ] 8-5 下一步：照 [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) 演練一次三分鐘 demo。

---

## 9. 常見錯誤對照表

### 9-A Gradle Sync 失敗：secrets plugin 備案

最可能原因：secrets plugin 2.0.1 與 AGP 9.3.2 不相容。若錯誤訊息出現 `secrets` 或 `mapsplatform.secrets-gradle-plugin`，改成「自己讀 `local.properties`」：

- [ ] A-1 `hmi/app/build.gradle.kts` **最上方**加：

```kotlin
import java.util.Properties
```

- [ ] A-2 在 `android { defaultConfig { ... } }` 裡面加（三個 BuildConfig 值缺一不可，否則 `ApiClient` 與 `MainActivity` 編譯會報 `Unresolved reference: BRAIN2_BASE_URL／SPEAK_SOURCE_CUE`）：

```kotlin
val props = Properties().apply {
    val f = rootProject.file("local.properties")
    if (f.exists()) f.inputStream().use { load(it) }
}
manifestPlaceholders["MAPS_API_KEY"] = props.getProperty("MAPS_API_KEY") ?: "MISSING_KEY"
buildConfigField("String", "BRAIN2_BASE_URL", "\"${props.getProperty("BRAIN2_BASE_URL") ?: "http://10.0.2.2:5001/"}\"")
buildConfigField("String", "SPEAK_SOURCE_CUE", "\"${props.getProperty("SPEAK_SOURCE_CUE") ?: "false"}\"")
```

- [ ] A-3 刪 `hmi/app/build.gradle.kts` 的 `alias(libs.plugins.secrets)` 那行與整個 `secrets { ... }` 區塊；刪 `hmi/build.gradle.kts` 的 `alias(libs.plugins.secrets) apply false` 那行。
- [ ] A-4 重新 Sync。

### 9-B 其他

| 症狀 | 可能原因 | 怎麼處理 |
|---|---|---|
| 畫面顯示「AI 連線異常」，Logcat 有 `Cleartext HTTP traffic to ... not permitted` | http 被系統擋 | 專案已設 `res/xml/network_security_config.xml` 並掛在 Manifest 的 `android:networkSecurityConfig`。若仍出現，確認這個檔案與 Manifest 那行沒被改掉，**Clean Project 後重 Run**。（注意：此設定不支援 `192.168.0.0/16` 這種網段寫法，所以檔內是「全部放行明文」） |
| 「AI 連線異常」但沒有 Cleartext 訊息（模擬器） | 判斷端沒開，或 `local.properties` 殘留真平板 IP | 桌機 `curl http://127.0.0.1:5001/status`；模擬器要 `http://10.0.2.2:5001/` |
| 「AI 連線異常」（真平板） | 用了 `10.0.2.2`／不同網路／防火牆／學校 Wi-Fi 隔離 | 第 3B、5 節；先用平板瀏覽器開 `http://<IP>:5001/status` |
| 「AI 連線異常」，兩台機器 ping 不通／瀏覽器打不開 `http://<IP>:5001/status` | **不在同一個 Wi-Fi、學校 Wi-Fi 的客戶端隔離、判斷端那台的防火牆擋 5001** | 先確認同一網段；Mac：系統設定 → 網路 → 防火牆允許 Python；Windows：允許 Python 的「專用網路」；仍不通 → **兩台都連同一支手機熱點**（備案），用熱點上的 IP 重填 `BRAIN2_BASE_URL` 並重新 Sync＋Run |
| Build 失敗：`BuildConfig.java: illegal start of expression` | `local.properties` 有鍵沒值（如 `SPEAK_SOURCE_CUE=`） | 填值或整行刪掉（沒寫會退回預設，寫了就不能空）；`preflight` 的 1b 會抓到 |
| Sync 卡在下載 JDK／`foojay` 連線失敗 | `gradle/gradle-daemon-jvm.properties` 要求 JDK 21，本機找不到又連不上 foojay | 確認 Android Studio 內建 jbr-21 被選為 Gradle JDK；或設 Proxy／改用手機熱點讓它能下載 |
| 改了 `BRAIN2_BASE_URL` 沒效果 | 值是編譯時寫入的 | 重新 Sync ＋ 重新 Run（不是只重開 App） |
| 麥克風沒反應、不聆聽 | 沒授權／模擬器麥克風沒開 | 第 7-1、3A-5 |
| 沒聲音／唸不出中文 | 沒中文 TTS | 第 7-2 |
| **第一則警示無聲** | TTS 引擎剛啟動還沒就緒 | Demo 前先開著 App 暖機 1～2 分鐘，或先送一次測試警示 |
| 一直重問「請問您還好嗎」又沒聽到 | STT 沒網路／沒中文辨識／麥克風沒開 | 第 7-3、3A-5；最多重問 5 次後自動放棄 |
| 地圖灰屏／空白 | 沒設 `MAPS_API_KEY`、Cloud 沒啟用 Maps SDK for Android，或映像沒 Google Play | 第 2、3A 節；改金鑰後要重新編譯 |
| 導航沒開 Google 地圖、出現 Toast「找不到地圖 App」 | 映像沒 Google 地圖、沒登入 | 第 3A-2～3A-4；沒有 Google 地圖時會退回 `geo:` 通用地圖 |
| Sync 報 `Gson`／`NullPointerException`（缺欄位） | 後端新增欄位或舊後端缺欄位 | 所有資料類別欄位都有預設值，Gson 缺欄位會套預設；若是自己新增資料類別，**每個欄位都要給預設值**，否則缺一個欄位就會變 null |
| Sync 報 `Failed to find target android-36.1` | 沒裝 SDK 平台 | 第 0-3 |
| Gradle 報 JDK 版本不對／找不到 JDK 21 | Gradle JDK 沒選 jbr-21 | 第 0-2 |
| 雲端燈一直黃 | 沒設 `GEMINI_API_KEY` 或桌機沒網 | 第 4-4；看 `curl .../status` 的 `cloud_available` |
| 「本地 AI」燈紅 | Ollama 沒開 | 開 Ollama 應用程式，`ollama list` 確認有兩個模型 |
| GPS 燈黃／紅 | 沒權限／模擬器沒設座標 | 第 7-1、3A-6 |
| 找不到 `FlowRow`／要求 OptIn | Compose BOM 被改舊 | 檢查 `gradle/libs.versions.toml` 的 `composeBom` 沒被改 |

**重要原則：任何錯誤訊息貼給別人（包含 AI）之前，先確認不含你的 API 金鑰。**
