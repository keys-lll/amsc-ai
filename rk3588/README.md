# RK3588 邊緣 AI 整合說明

AMSC AI 在 Rockchip RK3588 / RK3588S（16 GB RAM）上採全離線 CPU + NPU 異質架構：

| 服務 | 連接埠 | 模型與引擎 | 運算分配 |
| :--- | :--- | :--- | :--- |
| **主對話 LLM** | `:8088` | `MiniCPM5-15B-A2.5B`（2M-W4A8 + QuaRot H2048 + DSpark Tree） | 4×A76 CPU SDOT MoE + 3-Core NPU |
| **中文語音辨識 ASR** | `:8089` | `SenseVoiceSmall`（ONNX int8） | 4×A76 CPU 錯峰（`asr_server.py --backend cpu --threads 4`） |
| **語意嵌入 Embed** | `:11434` / `:18081` | `bge-m3-Q8_0.gguf` | 4×A55 CPU |
| **視覺疲勞偵測** | `:5002` | MediaPipe 478 點 + Stats-LR + 非對稱 EMA | CPU（預設，避免與 15B 搶 NPU） |
| **判斷與對話中樞** | `:5001` | `brain2` Flask Hub + `intent_clf` | CPU |

## 相關倉庫與文件
- **MiniCPM5-15B RK3588 獨立部署倉庫（C++ 引擎、打包腳本與完整教學）**：https://github.com/keys-lll/MiniCPM5-15B-RK3588-NPU
- **預打包權重（Hugging Face，Apache-2.0）**：https://huggingface.co/Liao00a00/MiniCPM5-15B-A2.5B-RK3588-RKP4
- **Android 前鏡頭分塊 UDP 串流設定**：[ANDROID_CAMERA.md](ANDROID_CAMERA.md)
- **Android 車機 App 建置與簽章發行**：[BUILD_ANDROID.md](BUILD_ANDROID.md)
