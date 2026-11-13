import sys
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix

from brain2.cloud_client import classify_reply_cloud
from brain2.intent_classifier import LABELS, classify
from brain2.ml.dataset import DATA_DIR
from brain2.reply_intent import classify_reply_ollama

# 2026-10-01新增（設計文件§3.3「評估」）：用同一批 held-out 句子比較三種判法的準確率與速度，
# 證明「改成本地分類器」沒有犧牲準確率、而且快很多。會真的打 Gemini（約 90 次）與 Ollama，
# 只在需要產報告時手動執行：.venv/bin/python -m brain2.ml.compare_intent
HELDOUT_PATH = DATA_DIR / "intent_heldout.tsv"
REPORT_PATH = Path(__file__).resolve().parent / "reports" / "intent_comparison.md"
ALL_LABELS = list(LABELS) + ["unclear"]


def load_heldout() -> list[tuple[str, str]]:
    rows = []
    for line in HELDOUT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        text, label = line.split("\t")
        rows.append((text, label))
    return rows


def run(name: str, predict, samples, pause_sec: float = 0.0) -> dict:
    predictions, seconds = [], []
    for index, (text, _) in enumerate(samples, start=1):
        started = time.monotonic()
        try:
            predictions.append(predict(text))
        except Exception as error:
            print(f"  [{name}] 第 {index} 句失敗：{type(error).__name__}: {error}")
            predictions.append("unclear")
        seconds.append(time.monotonic() - started)
        # 2026-10-02修正：Gemini 免費額度約 15 次/分鐘，每句停 4 秒避免被限流
        # （停頓在計時之後，不算進每句秒數）
        if pause_sec:
            time.sleep(pause_sec)
        if index % 20 == 0:
            print(f"  [{name}] {index}/{len(samples)}")
    y_true = [label for _, label in samples]
    # held-out 裡沒有 unclear 這一類，所以判成 unclear 一律算錯——這對本地分類器最嚴格
    return {
        "name": name,
        "accuracy": accuracy_score(y_true, predictions),
        "matrix": confusion_matrix(y_true, predictions, labels=ALL_LABELS),
        "avg_sec": sum(seconds) / len(seconds),
        "max_sec": max(seconds),
    }


def matrix_md(matrix) -> list[str]:
    lines = ["| 真實＼預測 | " + " | ".join(ALL_LABELS) + " |", "|---|" + "---|" * len(ALL_LABELS)]
    for label, row in zip(ALL_LABELS, matrix):
        if label == "unclear":
            continue  # 真實標籤不會是 unclear，這列全 0，不印
        lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    return lines


def main() -> None:
    samples = load_heldout()
    only = sys.argv[1:] or ["local", "cloud", "ollama"]
    runners = {
        "local": ("本地分類器（bge-m3＋邏輯迴歸）", lambda text: classify(text)[0]),
        "cloud": ("雲端 Gemini 四選一", classify_reply_cloud),
        "ollama": ("本地 Ollama gemma4:e2b 三選一（舊法，無 question 類）", classify_reply_ollama),
    }
    # 2026-10-02修正：只有雲端要節流；本地與 Ollama 不受限流影響，不必停
    pauses = {"cloud": 4.0}
    results = [run(runners[key][0], runners[key][1], samples, pauses.get(key, 0.0)) for key in only]

    lines = ["# 意圖判定三種做法比較", "", f"- 測試句：{len(samples)} 句（訓練時切出的 held-out，三種做法用同一批）", ""]
    lines += ["| 做法 | 準確率 | 平均每句秒數 | 最慢一句 |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['name']} | {r['accuracy']:.1%} | {r['avg_sec']:.3f} | {r['max_sec']:.2f} |")
    for r in results:
        lines += ["", f"## {r['name']}", *matrix_md(r["matrix"])]
    lines.append("")
    lines.append("註：Ollama 舊法沒有 question 類，所有「在問問題」的句子它一定答錯，這正是要加第三類的原因。")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n報告已存到 {REPORT_PATH}")


if __name__ == "__main__":
    main()
