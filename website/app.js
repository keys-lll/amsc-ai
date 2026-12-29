// Interactive Fatigue Gauge + Streaming Chat Simulator
const gaugeArc = document.getElementById("gaugeArc");
const gaugeValue = document.getElementById("gaugeValue");
const gaugeState = document.getElementById("gaugeState");
const chatOutput = document.getElementById("chatOutput");
const simButtons = document.querySelectorAll(".sim-btn");

const ARC_LEN = 276.46;
let currentScore = 12;
let typeTimer = null;

function setGauge(targetScore, stateText, level, message) {
  const colors = {
    safe: "#2dd4bf",
    warn: "#fbbf24",
    danger: "#f87171",
  };
  const cls = {
    safe: "gauge-state state-safe",
    warn: "gauge-state state-warn",
    danger: "gauge-state state-danger",
  };

  gaugeArc.style.stroke = colors[level];
  gaugeArc.style.strokeDashoffset = (ARC_LEN * (1 - targetScore / 100)).toFixed(2);
  gaugeState.textContent = stateText;
  gaugeState.className = cls[level];

  // Smooth number animation
  const start = currentScore;
  const diff = targetScore - start;
  const steps = 18;
  let step = 0;
  const anim = setInterval(() => {
    step++;
    const val = Math.round(start + (diff * step) / steps);
    gaugeValue.textContent = val;
    if (step >= steps) {
      currentScore = targetScore;
      clearInterval(anim);
    }
  }, 24);

  // Typewriter streaming simulation
  if (typeTimer) clearInterval(typeTimer);
  chatOutput.textContent = "";
  let idx = 0;
  typeTimer = setInterval(() => {
    idx++;
    chatOutput.textContent = message.slice(0, idx);
    if (idx >= message.length) {
      clearInterval(typeTimer);
      typeTimer = null;
    }
  }, 28);
}

simButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    simButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    setGauge(
      Number(btn.dataset.score),
      btn.dataset.state,
      btn.dataset.level,
      btn.dataset.msg
    );
  });
});

// Architecture Interactive Node Details
const archNodes = document.querySelectorAll(".arch-node");
const archDetail = document.getElementById("archDetail");

const nodeDetails = {
  hmi: {
    title: "Android 車機端（hmi/）技術細節",
    body: "透過 <code>AndroidCameraControl.kt</code> 單次轉換 320px JPEG Q45 影格，以 1200-byte 分塊 UDP（8 FPS）穩定傳送至 RK3588 <code>:5002</code>；語音以 <code>NpuAudioRecorder.kt</code>（16kHz PCM + RMS VAD）封裝 WAV 上傳至 <code>/asr</code>，並透過 <code>/respond/stream</code> 即時逐字顯示與 <code>StreamSpeech.kt</code> 分段播報。",
  },
  brain1: {
    title: "視覺疲勞偵測（brain1/）技術細節",
    body: "於 RK3588 CPU 錯峰執行 <code>MediaPipe FaceLandmarker</code>（避免與常駐 3-Core NPU 的 MiniCPM5-15B 搶鎖），完成 2 秒開機個人校正後，結合閉眼（1.8s）、轉頭／點頭（2.5s）、哈欠（2.0s）門檻與非對稱 EMA 平滑器（<code>alpha_up=0.12 / alpha_down=0.30</code>）即時輸出 0–100 疲勞指數。",
  },
  brain2: {
    title: "判斷與對話中樞（brain2/）技術細節",
    body: "Flask 服務監聽 <code>:5001</code>，整合警示分級、安全預規則（緊急／酒駕／微睡眠攔截）、<code>BGE-M3 + intent_clf</code> 本地意圖分類（0.025 秒／句、準確率 92.9%）、附近休息站查詢與 Hybrid 斷線自動降級，並提供 SSE 串流端點 <code>POST /respond/stream</code>。",
  },
  rk3588: {
    title: "RK3588 異質邊緣推論引擎（rk3588/）技術細節",
    body: "<code>minicpm_adapter.py</code>（<code>:8088</code>）常駐預載 <strong>MiniCPM5-15B-A2.5B</strong>（4×A76 CPU SDOT MoE + 3-Core NPU，開機 4.1s 預熱，TTFT 0.77s）；<code>asr_server.py</code>（<code>:8089</code>）於 A76 大核錯峰執行 <strong>SenseVoiceSmall ONNX int8</strong>；<code>bge-m3</code> 嵌入服務常駐 <code>:11434</code>。",
  },
};

archNodes.forEach((node) => {
  node.addEventListener("click", () => {
    archNodes.forEach((n) => n.classList.remove("active"));
    node.classList.add("active");
    const info = nodeDetails[node.dataset.node];
    archDetail.innerHTML = `<div class="detail-title">${info.title}</div><div class="detail-body">${info.body}</div>`;
  });
});
