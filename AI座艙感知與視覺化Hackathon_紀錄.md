# AI 座艙感知與視覺化 Hackathon

主辦：財團法人資訊工業策進會（III）/ 4SA × AUO Mobility Solutions Corporation（AMSC）
聯盟：關鍵產業智慧次系統國際供應鏈聯盟（4SA）× AMSC
官網：https://brandstudio.tnlmedia.com/2026/AMSC4SAHACKATHON/index.html
**正式簡章：`2026 AI 座艙感知與視覺化 Hackathon 競賽簡章_V10.pdf`（2026-09-17 取得，這是官方正式版，優先於之前的討論版v14跟官網資訊）**

## ✅ 時程已由 V10 官方簡章確認（不再是猜測）

| 項目 | 時間 |
|---|---|
| 報名截止 | **2026/10/7（三）12:00** |
| 初審結果公告 | **2026/10/14（三）** |
| 決賽日期 | **2026/10/20（二）** |

主辦單位保留視實際執行情形調整時程並公告的權利。決賽地點、報到時間、實作組設備測試安排「將另行公告」，還要留意後續通知。

## 競賽組別

| | 實作組 Implementation | 創意組 Concept |
|---|---|---|
| 產出 | 可運作 Prototype/Demo（Automotive Android） | Concept Proposal（影片＋簡報，免寫程式） |
| 決賽展示 | 現場 Demo + Pitch（8分鐘+QA 5分鐘） | Pitch + Concept（8分鐘+QA 5分鐘） |
| 評分重點 | 創新25%／**技術完成度35%**／UX20%／商業10%／Pitch10% | **創新40%**／技術10%／UX20%／商業15%／Pitch15% |
| 首獎 | 15萬（銀10萬／銅5萬／優選3萬×3／佳作1萬×6，小計45萬/12組） | 8萬（銀5萬／銅3萬／優選1.5萬×3／佳作5000×9，小計25萬/15組） |

總獎金 70 萬，共 27 組得獎。

## 報名資格

- 大專院校學生或社會人士，個人或組隊（2–5人，不可跨隊）
- 每隊可加最多 2 位指導老師（不限學校，不算入隊員人數）
- 隊長須具中華民國國籍
- 一案一報名，同隊要投多案要分次報名

## 三大提案方向

1. **AI Cabin Perception Visualization** — 把 OMS（乘員監控）、DMS（駕駛監控）、Child Presence Detection 等感知結果，用直覺又有價值的方式呈現給使用者
2. **Context-Aware Smart Cockpit UX** — AI 依車內外情境自動調整顯示內容與介面配置
3. **Next Generation AI Agent Interface** — 車載 AI Agent 如何透過視覺化介面跟使用者互動、建立信任感

提案要涵蓋：AI Perception（感知什麼）→ Reasoning（如何判斷推理）→ Visualization（如何視覺化決策）→ Application（Display/HUD/Multi-display）。

## 實作組技術規格（如果走這組要注意）

- **HMI App**：自己準備 Android Emulator（NB/PC）或 Android Tablet，Android 14 以上，Target SDK 34；不強制用 AAOS 硬體，但設計上要能後續移植到 AAOS/CDC；**不能依賴 Samsung SDK、Xiaomi SDK 或特殊平板功能**
- **AI Engine** 三選一，權重不同（技術完成度加權）：
  - Cloud AI（Cloud LLM/VLM，API Key 自備）—— 不加分
  - Offline AI（本地模型/Local Agent/Local SLM/Local RAG）—— **技術權重加15%**
  - **Hybrid AI（最鼓勵）**：Offline First、斷網時保留核心功能、連網後增強 —— **技術權重加30%**，決賽須展示斷網與恢復連網
- AI Box 自備，不限 Jetson/NUC/Mini PC/任意 Edge Device
- ⚠️ 加權僅適用於「技術完成度」這一項評分，**加權後不得超過該項滿分**；而且**要評審確認真的做出可操作Demo才給加權**，只在文件裡畫架構圖不算數（見下方「重要規則」）

## 初賽繳交（死線 10/7 12:00）

**⚠️ 頁數規定跟之前記的不一樣，以這份官方版為準：簡報上限改為 20 頁**（含封面/目錄/封底），不是之前討論版寫的15頁。

**報名要準備的 5 份文件**（信件主旨格式：`(實作組) 團隊名「提案名」[2026黑客松]報名文件`）：
1. 報名表 PDF（附件二，個人/團隊 2-5人、隊長資料、成員資料、指導老師最多2位、提案摘要300字內）
2. 提案簡報 PPT檔＋PDF檔（20頁上限）
3. 方案說明影片：**3分鐘以內、MP4/MOV、1920×1080以上、16:9、500MB以下（建議）、中文或英文字幕/配音**，上傳YouTube「不公開」，連結放信件內文
4. AI 技術與第三方元件揭露表 PDF（附件三，見下方模板）
5. 全部寄到 bochentsai@iii.org.tw、lizhsieh@iii.org.tw

**初審簡報 7 個章節**（官方模板，之前記的8項要更新成這個）：
團隊背景／提案概述（**不超過2頁**）／目標對象與痛點分析／解決方案設計／AI應用方法／獨特優勢與差異化／預期效益與落地評估

入圍決賽的隊伍要簽著作財產權授權暨肖像授權同意書（附件一）。

## ⚠️ 重要規則：Hybrid AI／Offline AI 加權要「真的做出來」才算數

> 「Hybrid AI 及 Offline AI 加權須經評審確認作品實際完成相應功能後始得適用。**僅於提案文件或架構圖中描述，但未完成可操作 Demo 者，不適用加權。**」

這條對我們影響很大：**光是簡報畫架構圖、寫我們做了 Hybrid AI 是不夠拿到 +30% 的**，一定要有真的能操作的 Demo 證明離線/連網都真的動——這也是為什麼我們照 TDD 一步步寫測試、確保每個環節真的能跑，不是只求「看起來有做」。

決賽 Demo 規定：「至少須完成一項端到端使用情境，包含使用者輸入或座艙資訊、AI 處理結果及 HMI 視覺化回饋。預錄影片可作為備援，但不得完全取代現場可操作 Demo。」

## AI 技術與第三方元件揭露表（附件三）要填的欄位

團隊名稱／提案名稱／參賽組別／**AI架構類型**（Cloud AI／Offline AI／Hybrid AI／概念規劃尚未確定）／**AI Model 名稱及版本**／**AI Model/Service Provider**／**使用之 Framework、Library 或 Agent 工具**（官方範例列了5類：本地端模型推論框架、Agent/RAG開發框架、Android UI開發框架、網路通訊Library、本地資料庫工具）／雲端AI服務或第三方API。

**這剛好對應我們目前在做的東西**：本地端模型推論框架＝Ollama，Android UI開發框架＝之後隊友要選的，網路通訊Library＝我們 Flask 那層，雲端AI服務＝Google Gemini。之後準備這張表可以直接照這個結構填。

## 決賽日（10/20）

**官方 V10 簡章沒有給精確流程表**（之前討論版v14寫的08:30-17:00那份是內部草案，時程可能會變）——V10 只說「決賽地點、報到時間及實作組設備測試安排，將另行公告」，**要等後續通知，先不要照舊時程規劃行程**。

確定的是：**Mentor Clinic（業師輔導）是決賽團隊專屬福利**，決賽當天會安排，由 AMSC 領軍、邀集人機介面/智慧座艙/AI應用/UX設計/行銷策略/商務管理等領域的業界學界專家一對一指導。入圍後可依 Mentor 建議優化簡報、HMI、Demo、Pitch 內容，**但不得更換主要提案主題或改成跟初審作品實質不同的東西**。

## 評審團（建議名單，簡報標註「可調整」）

AMSC 陳昱吉處長（主委）、台灣智慧駕駛沈大維執行長、輝創電子江世豐總經理、歐特明曾怡舜總監、資策會蔡明宏總監、明志科大楊俊明副教授、台大電機施吉昇教授、台師大設計王千睿教授、北大陳宥杉副校長、南藝大洪一平教授、台大陳炳宇特聘教授。

## 聯絡方式

- bochentsai@iii.org.tw（蔡先生）
- lizhsieh@iii.org.tw（謝小姐）

## 專有名詞小抄（實作組用）

| 縮寫 | 全名 | 白話意思 |
|---|---|---|
| SDV | Software Defined Vehicle | 軟體定義車輛，功能靠 OTA 更新解鎖，不是出廠就固定 |
| OTA | Over-The-Air | 空中更新，像手機系統更新不用回店裡 |
| HMI | Human-Machine Interface | 人機介面，你要做的那個 App 本質上就是 HMI |
| UX / UI | User Experience / Interface | UI是畫面長相，UX是用起來的整體體驗 |
| PoC | Proof of Concept | 概念驗證，證明技術可行的最小版本，決賽Demo本質就是PoC |
| OMS | Occupant Monitoring System | 乘員監控系統，看車內有沒有人、在做什麼 |
| DMS | Driver Monitoring System | 駕駛監控系統，OMS的子集，專盯駕駛疲勞/分心 |
| Child Presence Detection | — | 熄火後偵測後座有沒有留下小孩/寵物 |
| AAOS | Android Automotive OS | Google官方車機專用Android系統，跟手機Android不同版本 |
| CDC | Cockpit Domain Controller（✅已由V10官方簡章證實，之前的推測是對的） | 座艙域控制器，智慧座艙中負責應用程式運行、顯示與相關功能整合的運算平台 |
| Agent | — | 能根據使用者需求、座艙資訊或系統狀態，進行判斷、規劃及呼叫工具或服務的AI軟體機制（官方定義） |
| Target SDK 34 | — | 對應 Android 14，開發者鎖定的API等級，跟系統版本號是同一件事的兩種標籤 |
| Cloud AI | — | 呼叫網路AI服務，不加分 |
| Offline AI | — | AI模型跑在本地裝置，斷網也動，技術完成度+15% |
| Hybrid AI | — | 斷網保核心功能、連網再增強，官方最推薦，技術完成度+30% |
| LLM / VLM | Large Language / Vision-Language Model | 懂文字／懂文字+看得懂圖像的AI模型 |
| SLM | Small Language Model | LLM縮小版，犧牲能力換取能塞進小裝置 |
| RAG | Retrieval-Augmented Generation | AI回答前先查自己的知識庫，避免亂講 |
| Edge Device / AI Box | — | 跑Offline/Hybrid AI的邊緣裝置（Jetson/NUC等），運算在現場不送雲端 |
| Demo / Pitch | — | Demo=現場操作展示；Pitch=對評審的口頭簡報 |

## 待確認

- ~~報名截止到底是 9/30 還是 10/7~~ → **已確認是 10/7 12:00（V10官方簡章）**
- ~~要走實作組還是創意組~~ → **已確定：實作組**
- 隊友三位分工：視覺（大腦①）／HMI／本人（大腦②Hybrid AI），第四位角色待補
- 這是誰指派的（教授？學姊？系上公告？）——關係到要不要跟論文主線（移動機器人）綁在一起做
- 決賽地點、報到時間、設備測試安排——主辦單位說「將另行公告」，還沒發布
- 隊長是誰（要具中華民國國籍，負責報名跟所有繳交文件的窗口）
- 兩位指導老師人選（最多2位，不算隊員人數，非必填）
