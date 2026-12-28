# RK3588 邊緣 AI 部署總覽

目前 AMSC AI 在 Rockchip RK3588 / RK3588S（16 GB RAM）上採用 **全離線 CPU + NPU 異質部署架構**：

| 服務 | 連接埠 | 模型與引擎 | 運算分配 | 教學文件 |
| :--- | :--- | :--- | :--- | :--- |
| **主對話 LLM** | `:8088` | `MiniCPM5-15B-A2.5B`（2M-W4A8 + QuaRot H2048 + DSpark Tree） | 4×A76 CPU SDOT MoE + 3-Core NPU | [minicpm5_deploy/README.md](minicpm5_deploy/README.md) |
| **中文語音辨識 ASR** | `:8089` | `SenseVoiceSmall`（ONNX int8） | 4×A76 CPU 錯峰（`asr_server.py --backend cpu --threads 4`） | [minicpm5_deploy/README.md](minicpm5_deploy/README.md) |
| **語意嵌入 Embed** | `:11434` / `:18081` | `bge-m3-Q8_0.gguf` | 4×A55 CPU | `embed_adapter.py` |
| **視覺疲勞偵測** | `:5002` | MediaPipe 478 點 + Stats-LR + 非對稱 EMA | CPU（預設，避免與 15B 搶 NPU） | [ANDROID_CAMERA.md](ANDROID_CAMERA.md) |
| **判斷與對話中樞** | `:5001` | `brain2` Flask Hub + `intent_clf` | CPU | 根目錄 [README.md](../README.md) |

## 相關文件
- **MiniCPM5-15B RK3588 完整編譯、打包與部署教學**：[rk3588/minicpm5_deploy/README.md](minicpm5_deploy/README.md)
- **Android 前鏡頭分塊 UDP 串流設定**：[rk3588/ANDROID_CAMERA.md](ANDROID_CAMERA.md)
- **Android 車機 App 建置與簽章發行**：[rk3588/BUILD_ANDROID.md](BUILD_ANDROID.md)
