import argparse
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import LinearSVC

from brain2.intent_classifier import CONFIDENCE_THRESHOLD, LABELS, MODEL_PATH
from brain2.intent_safety import safety_override
from brain2.stt_normalize import CORRECTIONS, normalize_stt
from brain2.ml.augment_stt import STT_HELDOUT_PATH, SUBSTITUTIONS, augment_training, make_stt_heldout
from brain2.ml.dataset import (
    HELDOUT_PATH,
    load_heldout,
    load_labeled_sentences,
    split_by_heldout,
)
from brain2.semantic_search import get_embedding

# 2026-10-01新增（設計文件§3.3）：訓練腳本。流程＝讀語料 → 切 80/20 → 每句轉 bge-m3 向量
# → 邏輯迴歸 → 用沒看過的 20% 評估 → 存模型＋held-out 句子＋報告。
# 執行：.venv/bin/python -m brain2.ml.train_intent（需要本機 Ollama 跑著、已 pull bge-m3）
#
# 2026-10-02新增（意圖強化）：
#   --eval-stt      同時報「乾淨測試集」與「語音辨識錯字測試集」準確率（並試訓一個加強版做前後對照）
#   --augment-stt   訓練集每句以 50% 機率多加一個錯字版（只加訓練、不碰測試）；預設關
#   --before-model  拿舊模型檔在同兩份測試集上量一次，當報告的「改進前」欄
#   C 的選擇：訓練集上 5 折分層交叉驗證比 C∈{0.3,1,3,10} 的邏輯迴歸與 LinearSVC(C=1)，挑 CV 最好的 C
REPORT_PATH = Path(__file__).resolve().parent / "reports" / "intent_train_report.md"
C_GRID = (0.3, 1.0, 3.0, 10.0)
AUGMENT_GAP_POINTS = 3.0  # 錯字版比乾淨版低 ≥ 3 個百分點才值得啟用增強（brief 裁定 5）

_embedding_cache: dict[str, list[float]] = {}


def embed_all(sentences: list[str]) -> np.ndarray:
    # 一句一句打 Ollama；同一句只算一次（--eval-stt 時乾淨版與增強版會有大量重複）。
    # CPU 忙的時候單句可能超過預設 10 秒，所以給 120 秒逾時、失敗重試 3 次，不然跑到一半整個停掉
    vectors = []
    started = time.monotonic()
    for index, sentence in enumerate(sentences, start=1):
        if sentence not in _embedding_cache:
            for attempt in range(3):
                try:
                    _embedding_cache[sentence] = get_embedding(sentence, timeout=120)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        vectors.append(_embedding_cache[sentence])
        if index % 100 == 0:
            print(f"  已轉 {index}/{len(sentences)} 句（{time.monotonic() - started:.1f} 秒）")
    return np.array(vectors)


def threshold_table(probabilities: np.ndarray, y_true: list[str], y_pred: list[str]) -> str:
    # 不自動調門檻（改門檻是控制者的事），只把 0.5/0.6/0.7 三個候選的「有多少句會被判 unclear、
    # 剩下的準確率多少」列出來給人看（設計文件§3.3：門檻依驗證集調，但初值固定 0.6）
    best = probabilities.max(axis=1)
    lines = ["| 門檻 | 判成 unclear 的比例 | 其餘句子的準確率 |", "|---|---|---|"]
    for threshold in (0.5, 0.6, 0.7):
        keep = best >= threshold
        kept_acc = accuracy_score(np.array(y_true)[keep], np.array(y_pred)[keep]) if keep.any() else float("nan")
        lines.append(f"| {threshold} | {(~keep).mean():.1%} | {kept_acc:.1%} |")
    return "\n".join(lines)


def compare_c_values(x_train: np.ndarray, y_train: list[str], seed: int = 42) -> tuple[float, list[tuple[str, float, float]]]:
    # 5 折分層交叉驗證（stratified k-fold CV）＝把訓練集切 5 份輪流當驗證、其餘當訓練，
    # 每個設定得到 5 個準確率取平均與標準差。比單一次切分穩，不會因為某次切法剛好好運就選錯 C。
    # C 是「正則化強度的倒數」：C 小＝模型被綁得緊、不敢太彎；C 大＝敢貼資料、但容易過擬合。
    # LinearSVC 沒有 predict_proba（給不出機率，門檻用不了），所以只當對照、不部署
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows: list[tuple[str, float, float]] = []
    best_c, best_score = C_GRID[0], -1.0
    for c in C_GRID:
        scores = cross_val_score(LogisticRegression(max_iter=2000, C=c, class_weight="balanced"), x_train, y_train, cv=folds)
        rows.append((f"LogisticRegression C={c}", float(scores.mean()), float(scores.std())))
        # 平手時留前面那個（較小的 C＝較保守、較不容易過擬合）
        if scores.mean() > best_score + 1e-9:
            best_c, best_score = c, float(scores.mean())
    svc_scores = cross_val_score(LinearSVC(C=1.0, class_weight="balanced", max_iter=10000), x_train, y_train, cv=folds)
    rows.append(("LinearSVC C=1（無機率，僅對照）", float(svc_scores.mean()), float(svc_scores.std())))
    return best_c, rows


def evaluate(model, x: np.ndarray, y: list[str]) -> dict:
    probabilities = model.predict_proba(x)
    y_pred = [str(model.classes_[i]) for i in probabilities.argmax(axis=1)]
    return {"accuracy": accuracy_score(y, y_pred), "pred": y_pred, "proba": probabilities}


def fit_lr(x: np.ndarray, y: list[str], c: float) -> LogisticRegression:
    # 邏輯迴歸：線性模型、幾百句就能訓練、predict_proba 直接給每類機率（門檻要用）。
    # class_weight="balanced" 防三類句數不一樣時偏向多的那類
    model = LogisticRegression(max_iter=2000, C=c, class_weight="balanced")
    model.fit(x, y)
    return model


def wrong_table(rows: list[tuple[str, str]], pred: list[str], stt_rows: list[tuple[str, str]] | None = None) -> list[str]:
    lines = ["| 句子 | 真實 | 預測 |", "|---|---|---|"]
    for index, ((text, label), guess) in enumerate(zip(rows, pred)):
        if label != guess:
            shown = text if stt_rows is None else f"{text}（原句：{stt_rows[index][0]}）"
            lines.append(f"| {shown} | {label} | {guess} |")
    return lines if len(lines) > 2 else ["（無）"]


def eval_with_normalize() -> None:
    # 2026-10-02新增（意圖保險）：只重算 held-out 推論，不重訓、不寫 joblib、不重生錯字測試集。
    # 載入現有模型 → 乾淨/錯字兩組各算「前（原句）」與「後（糾錯＋安全覆蓋）」準確率。
    # 主數字用 argmax（與報告其他準確率同一把尺）；另附套 0.6 門檻（上線實際行為，unclear 算錯）的數字
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    clean_rows = load_heldout()
    stt_rows = load_heldout(STT_HELDOUT_PATH)
    labels = [label for _, label in clean_rows]
    assert labels == [label for _, label in stt_rows], "錯字測試集與乾淨測試集不是同一份順序"

    def predict(texts: list[str], normalize: bool) -> tuple[list[str], list[str]]:
        used = [normalize_stt(t) if normalize else t for t in texts]
        proba = model.predict_proba(embed_all(used))
        argmax = [str(model.classes_[i]) for i in proba.argmax(axis=1)]
        thresholded = [a if p.max() >= CONFIDENCE_THRESHOLD else "unclear" for a, p in zip(argmax, proba)]
        if not normalize:
            return argmax, thresholded
        out_a, out_t = [], []
        for text, a, t, p in zip(used, argmax, thresholded, proba):
            out_a.append(safety_override(text, a, float(p.max()))[0])
            out_t.append(safety_override(text, t, float(p.max()))[0])
        return out_a, out_t

    results = {}
    for name, rows in (("clean", clean_rows), ("typo", stt_rows)):
        texts = [t for t, _ in rows]
        before_a, before_t = predict(texts, False)
        after_a, after_t = predict(texts, True)
        results[name] = (texts, before_a, before_t, after_a, after_t)

    def acc(pred: list[str]) -> float:
        return accuracy_score(labels, pred)

    lines = ["## 推論端保險（糾錯字典＋安全關鍵字覆蓋；不重訓，只重算 held-out 推論）", ""]
    lines += ["| 測試集 | 保險前（argmax） | 保險後（argmax） | 保險前（0.6 門檻） | 保險後（0.6 門檻） |", "|---|---|---|---|---|"]
    names = {"clean": "乾淨", "typo": "錯字"}
    for name, (texts, ba, bt, aa, at) in results.items():
        lines.append(f"| {names[name]} | {acc(ba):.1%} | {acc(aa):.1%} | {acc(bt):.1%} | {acc(at):.1%} |")
        print(f"{names[name]}：前 {acc(ba):.1%} → 後 {acc(aa):.1%}（0.6 門檻：{acc(bt):.1%} → {acc(at):.1%}）")
    lines.append("")
    for name, (texts, ba, bt, aa, at) in results.items():
        drops = [(t, y, b, a) for t, y, b, a in zip(texts, labels, ba, aa) if b == y and a != y]
        gains = sum(1 for y, b, a in zip(labels, ba, aa) if b != y and a == y)
        lines.append(f"- {names[name]}組：由錯轉對 {gains} 句、由對轉錯 {len(drops)} 句。")
        for t, y, b, a in drops:
            lines.append(f"  - 變差：「{t}」真實 {y}，保險前 {b}，保險後 {a}")
    typo_gain_drops = [(t, y, b, a) for t, y, b, a in zip(results["typo"][0], labels, results["typo"][1], results["typo"][3]) if b == y and a != y]
    table = dict(SUBSTITUTIONS)
    overlap = sum(1 for wrong, right in CORRECTIONS.items() if wrong in table.get(right, []))
    # 2026-10-02新增（審查 I-2）：以下說明由程式固定輸出，重跑評估不會消失
    lines += [
        "",
        f"糾錯表 {len(CORRECTIONS)} 組，與 augment_stt 造錯字表（對→錯）重疊 {overlap} 組（同一組錯→對）。"
        "重疊代表錯字測試集裡有些錯字正好在字典內，錯字組的提升是『字典覆蓋已知錯字』的上界，不代表對所有真實辨識錯誤都有同樣效果。",
        "",
        "揭露：「不耀→不要、不勇→不用、部用→不用」三條曾在第一次評估看過錯字組失敗句後才補入（測試集洩漏）；"
        "審查發現它們是真詞前綴（不勇敢、不耀眼、部用品），已全數刪除，本節數字是刪除後重算的結果。",
        "歧義前綴鍵一律刪除或加後接字守衛（想誰只在後接 覺/著/了/到/一 或句尾才換），確保字典不會把正常句子改成疲勞句。",
        "安全覆蓋已知偏保守（寧可多問一句）：「不是很想睡」「沒那麼想睡」「哪有可能想睡」否定離強詞超過 2 字，仍會被覆蓋成 need_rest；"
        "「昨天很想睡，現在好多了」同理。",
    ]
    if typo_gain_drops:
        lines.append("錯字組保險後變差的句子（模型向量受糾錯後文字影響，不一定是安全覆蓋造成）："
                     + "；".join(f"「{t}」" for t, _, _, _ in typo_gain_drops))
    lines.append("")
    section = "\n".join(lines)
    text = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    marker = "## 推論端保險"
    if marker in text:
        text = text[: text.index(marker)].rstrip() + "\n\n"
    REPORT_PATH.write_text(text + section + "\n", encoding="utf-8")
    print(f"已更新報告 {REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-stt", action="store_true", help="同時報乾淨與語音辨識錯字測試集準確率")
    parser.add_argument("--augment-stt", action="store_true", help="訓練集加錯字版增強（預設關）")
    parser.add_argument("--before-model", type=Path, default=None, help="舊模型檔，用來量「改進前」準確率")
    parser.add_argument("--with-normalize", action="store_true", help="搭配 --eval-stt：不重訓，只量糾錯字典＋安全覆蓋的前後準確率")
    args = parser.parse_args()
    if args.with_normalize:
        if not args.eval_stt:
            parser.error("--with-normalize 要搭配 --eval-stt")
        eval_with_normalize()
        return

    samples = load_labeled_sentences()
    if not HELDOUT_PATH.exists():
        # 2026-10-02修正（審查 Minor 6）：held-out 名單是固定的，不存在代表檔案被誤刪；
        # 靜默重新切一份會讓前後準確率不是同一把尺，所以直接報錯
        raise FileNotFoundError(f"找不到固定的 held-out 測試集 {HELDOUT_PATH}，請從版本控制還原，不要重新切")
    # 沿用固定 held-out 名單，句子不會被拿去訓練（見 split_by_heldout）
    train, test = split_by_heldout(samples, load_heldout())
    print(f"語料共 {len(samples)} 句（訓練 {len(train)}／測試 {len(test)}）")

    print("轉訓練句向量…")
    x_train = embed_all([text for text, _ in train])
    y_train = [label for _, label in train]
    print("轉測試句向量…")
    x_test = embed_all([text for text, _ in test])
    y_test = [label for _, label in test]

    print("5 折交叉驗證比較 C 與 LinearSVC…")
    best_c, cv_rows = compare_c_values(x_train, y_train)
    for name, mean, std in cv_rows:
        print(f"  {name}: {mean:.1%} ± {std:.1%}")
    print(f"選到 C={best_c}")

    base_model = fit_lr(x_train, y_train, best_c)
    clean = evaluate(base_model, x_test, y_test)
    print(f"乾淨測試集準確率：{clean['accuracy']:.1%}")

    stt_rows = stt_result = aug_clean = aug_stt = None
    aug_model = None
    extra: list[tuple[str, str]] = []
    if args.eval_stt or args.augment_stt:
        stt_rows = make_stt_heldout(test, seed=42)
        STT_HELDOUT_PATH.write_text("\n".join(f"{t}\t{l}" for t, l in stt_rows) + "\n", encoding="utf-8")
        x_stt = embed_all([text for text, _ in stt_rows])
        stt_result = evaluate(base_model, x_stt, y_test)
        print(f"錯字測試集準確率：{stt_result['accuracy']:.1%}")
        # 試訓增強版（只拿訓練句加錯字版，測試集不碰）：不管最後要不要啟用都算出來，報告才有前後對照
        extra = augment_training(train, seed=43, probability=0.5)
        print(f"增強：訓練集額外加 {len(extra)} 個錯字版")
        x_extra = embed_all([text for text, _ in extra])
        aug_model = fit_lr(np.vstack([x_train, x_extra]), y_train + [label for _, label in extra], best_c)
        aug_clean = evaluate(aug_model, x_test, y_test)
        aug_stt = evaluate(aug_model, x_stt, y_test)
        print(f"增強後：乾淨 {aug_clean['accuracy']:.1%}／錯字 {aug_stt['accuracy']:.1%}")

    before = None
    if args.before_model is not None and stt_rows is not None:
        old = joblib.load(args.before_model)["model"]
        before = (evaluate(old, x_test, y_test)["accuracy"], evaluate(old, x_stt, y_test)["accuracy"])
        print(f"改進前舊模型：乾淨 {before[0]:.1%}／錯字 {before[1]:.1%}")

    use_aug = args.augment_stt
    final_model = aug_model if use_aug else base_model
    final_clean = aug_clean if use_aug else clean
    final_stt = aug_stt if use_aug else stt_result

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_model,
        "labels": list(LABELS),
        "embed_model": "bge-m3",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": len(train) + (len(extra) if use_aug else 0),
        "threshold": CONFIDENCE_THRESHOLD,
        "C": best_c,
        "augment_stt": use_aug,
    }
    joblib.dump(bundle, MODEL_PATH)

    report = classification_report(y_test, final_clean["pred"], labels=list(LABELS), digits=3)
    matrix = confusion_matrix(y_test, final_clean["pred"], labels=list(LABELS))
    matrix_lines = ["| 真實＼預測 | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for label, row in zip(LABELS, matrix):
        matrix_lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")

    lines = [
        "# 意圖分類器訓練報告",
        "",
        f"- 訓練時間：{bundle['trained_at']}",
        f"- 語料：{len(samples)} 句（訓練 {len(train)}／固定 held-out 測試 {len(test)}；held-out 不參與訓練）",
        f"- 向量：Ollama bge-m3（1024 維）；分類器：scikit-learn LogisticRegression(C={best_c}, balanced)；錯字增強：{'啟用' if use_aug else '未啟用'}",
        f"- **乾淨測試集準確率：{final_clean['accuracy']:.1%}**",
    ]
    if final_stt is not None:
        lines.append(f"- **錯字測試集準確率：{final_stt['accuracy']:.1%}**")
    lines += ["", "## C 與模型對照（訓練集 5 折分層交叉驗證）", "| 設定 | CV 平均準確率 | 標準差 |", "|---|---|---|"]
    lines += [f"| {name} | {mean:.1%} | {std:.1%} |" for name, mean, std in cv_rows]
    lines += ["", f"選到 C = {best_c}（CV 最高；平手取較小的 C）。", ""]
    if stt_result is not None:
        gap = (clean["accuracy"] - stt_result["accuracy"]) * 100
        lines += [
            "## 錯字測試與資料增強",
            "| 模型 | 乾淨測試集 | 錯字測試集 |",
            "|---|---|---|",
        ]
        if before is not None:
            lines.append(f"| 改進前（舊模型） | {before[0]:.1%} | {before[1]:.1%} |")
        lines.append(f"| 新語料、不增強 | {clean['accuracy']:.1%} | {stt_result['accuracy']:.1%} |")
        lines.append(f"| 新語料＋錯字增強（訓練多 {len(extra)} 句） | {aug_clean['accuracy']:.1%} | {aug_stt['accuracy']:.1%} |")
        lines += [
            "",
            f"錯字版比乾淨版低 {gap:.1f} 個百分點（啟用增強的門檻：≥ {AUGMENT_GAP_POINTS} 點）→ "
            + ("規則要求增強" if gap >= AUGMENT_GAP_POINTS else "不需要增強，維持預設關閉")
            + ("" if use_aug else "（但本次執行未加 --augment-stt，部署的是未增強模型）"),
            "",
        ]
    lines += ["## 分類報告（乾淨測試集）", "```", report, "```", "", "## 混淆矩陣（乾淨測試集）", *matrix_lines, ""]
    lines += ["## 乾淨測試集仍錯的句子", *wrong_table(test, final_clean["pred"]), ""]
    if final_stt is not None:
        lines += ["## 錯字測試集仍錯的句子", *wrong_table(stt_rows, final_stt["pred"], test), ""]
    lines += ["## 門檻候選（目前固定 0.6，不更動）", threshold_table(final_clean["proba"], y_test, final_clean["pred"]), ""]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"模型已存到 {MODEL_PATH}\n報告已存到 {REPORT_PATH}")


if __name__ == "__main__":
    main()
