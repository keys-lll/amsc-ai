"""訓練前驗證閘門（2026-10-03新增（路八））：train_stats_lr 訓練前讀 dataset_validation.json，把關資料品質。

比喻：工廠進料檢驗單。訓練是下單生產，驗證報告就是進料檢驗單：
- 沒有檢驗單、或檢驗單與現場的料對不上（換過、改名、新增、程式規則變了）→ 拒絕開工，先去驗；
- 檢驗單上判結構性 FAIL 的那幾批料、以及人工裁定檔判 exclude 的 → 不上產線，並列在報告裡；
- 其餘（WARN）照常使用但要在報告列出；老闆說硬上（--skip-validation）→ 可以，但報告與模型要蓋章「未驗證」。
為什麼獨立成一支輕量檔：validate_dataset 會 import multi_dataset，而 multi_dataset 又 import train_stats_lr，
train_stats_lr 若在檔頭 import validate_dataset 會形成循環；閘門只需要 json／pathlib／hashlib，放這裡最乾淨。

2026-10-03（路八 fix round 1）：
- I1 新鮮度改用「內容 sha256」而不是 mtime：訓練來源下的 CSV 集合（以 hash 計）必須與驗證時完全相同，排除也以 hash 為鍵
  （改名／搬移的 FAIL 檔繞不過去）；
- I2 新鮮度涵蓋 sidecar json 與所有相依程式碼；
- C2 排除只來自（a）驗證的結構性 FAIL（b）人工裁定檔 ml/reports/validation_review.json 的 exclude；其餘一律 WARN 並在報告列出。
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

_ML = Path(__file__).parent
DEFAULT_VALIDATION_JSON = _ML / "reports" / "dataset_validation.json"
DEFAULT_REVIEW_JSON = _ML / "reports" / "validation_review.json"
# 驗證與資料載入實際依賴的程式碼：任一個比驗證結果新，代表規則變了，舊結果不可信，必須重驗
CODE_FILES = tuple([_ML / n for n in ("train_stats_lr.py", "windowing.py", "multi_dataset.py", "dmd_annotations.py",
                                      "fl3d_annotations.py", "validate_dataset.py", "validation_gate.py")] +
                   [_ML / "extract_features.py"] +
                   # camera.py 定義 OPENCV_WARMUP_FRAMES（CSV 列 ↔ 影片幀的位移，標籤幀號對應全靠它）；fatigue_features 定義 CSV 欄位
                   [_ML.parent / "src" / "detectors" / n for n in ("window_stats.py", "fatigue_features.py")] +
                   [_ML.parent / "src" / "utils" / "camera.py"])
EXTRACT_PATTERN = r"python.* (-m ml\.extract_features|\S*ml/extract_features\.py)"


def extraction_running(output_roots=None) -> bool:
    """有 ml.extract_features（模組或腳本形式）還在跑＝特徵 CSV 還在寫入，驗證與訓練都不該開始。
    用 pgrep -f（不經 shell，所以不會比對到自己）；pgrep 不存在時視為沒有在跑。
    output_roots 給了就只在該程序的 --output 落在這些資料夾底下時才算（不被無關的暫存輸出擋住）。"""
    try:
        r = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True)   # macOS 與 Linux 通用（pgrep -a 在兩邊意義不同）
    except OSError:
        return False
    import re
    lines = [ln for ln in r.stdout.splitlines() if re.search(EXTRACT_PATTERN, ln)]
    if not lines:
        return False
    if not output_roots:
        return True
    roots = [str(Path(x).resolve()) for x in output_roots]
    for line in lines:
        if "--output" not in line:
            return True          # 沒指定 --output＝寫預設資料夾，保守視為相關
        out = line.split("--output", 1)[1].split()[0]
        if any(str(Path(out).resolve()).startswith(rt) for rt in roots):
            return True
    return False


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def snapshot(roots: dict, sources) -> dict:
    """{"csv": {來源: {相對路徑: sha256}}, "sidecar": {來源: {相對路徑: sha256}}}。
    為什麼用「相對路徑→hash」的完整對照表而不是 hash 集合：集合抓不到互換檔名、複製成新名字（昨天事故的型態）。
    sidecar 也記 hash：它決定 warmup 與 CSV↔影片配對，只看 mtime 可以被 cp -p 繞過。"""
    out = {"csv": {}, "sidecar": {}}
    for s in sources:
        r = Path(roots[s]) if s in roots else None
        csvs = sorted(r.rglob("*.csv")) if r is not None and r.is_dir() else []
        out["csv"][s] = {c.relative_to(r).as_posix(): sha256_file(c) for c in csvs}
        out["sidecar"][s] = {c.with_suffix(".json").relative_to(r).as_posix(): sha256_file(c.with_suffix(".json"))
                             for c in csvs if c.with_suffix(".json").exists()}
    return out


def current_csv_hashes(roots: dict, sources) -> dict:
    """{來源: {CSV 絕對路徑: sha256}}（只看訓練會用到的來源資料夾；資料夾不存在＝空）。"""
    out = {}
    for s in sources:
        r = Path(roots[s]) if s in roots else None
        out[s] = {str(c.resolve()): sha256_file(c) for c in sorted(r.rglob("*.csv"))} if r is not None and r.is_dir() else {}
    return out


def _mtime(p) -> float | None:
    """symlink 本身與它指到的檔案取較新者（staging 重新指向也算「變了」）；檔案不存在回 None。"""
    try:
        return max(os.lstat(p).st_mtime, os.stat(p).st_mtime)
    except OSError:
        return None


def load_review(path) -> list[dict]:
    """人工裁定檔：[{file, decision: keep|exclude, reason, who, date}]。不存在＝沒有裁定。"""
    p = Path(path) if path else DEFAULT_REVIEW_JSON
    if not p.exists():
        return []
    items = json.loads(p.read_text())
    if isinstance(items, dict):
        items = items.get("decisions", [])
    for it in items:
        if it.get("decision") not in ("keep", "exclude"):
            raise ValueError(f"validation_review.json：decision 必須是 keep 或 exclude（{it}）")
    return items


def _match(entry_file: str, rec: dict) -> bool:
    """裁定檔的 file 可以是完整路徑（精確比對路徑結尾）或單純檔名／stem（比對檔名；UTA 的 10.csv 會對到每個人，請寫完整路徑）。"""
    f = str(entry_file)
    if "/" in f:
        return Path(rec["csv"]).as_posix().endswith(Path(f).as_posix().lstrip("/"))
    return f in (rec["stem"], Path(rec["csv"]).name, Path(rec["csv"]).stem) or Path(f).stem == rec["stem"]


def apply_gate_full(validation_path, sources, roots: dict, skip: bool = False, code_files=None, review_path=None) -> dict:
    """回 {exclude: {CSV 路徑: 原因}, note: [報告行], validation_sha256, skipped, review_sha256, excluded: {...}}。
    不該開工就 raise SystemExit（訊息告訴使用者先跑哪個指令）。"""
    if extraction_running([roots[s] for s in sources if s in roots]):
        raise SystemExit("拒絕訓練：偵測到 ml.extract_features 還在跑（特徵 CSV 仍在寫入）。等它結束、重新驗證後再訓練。")
    if skip:
        return {"exclude": {}, "note": ["**未驗證（--skip-validation）：沒有檢查資料就訓練，模型可信度未知。**"],
                "validation_sha256": None, "skipped": True, "review_sha256": None}
    path = Path(validation_path) if validation_path else DEFAULT_VALIDATION_JSON
    hint = "請先跑 `python -m ml.validate_dataset --sources dmd,dmd_distraction,nitymed_fl3d,uta`（或加 --skip-validation 強制，不建議）"
    if not path.exists():
        raise SystemExit(f"拒絕訓練：找不到驗證結果 {path}。{hint}")
    try:
        doc = json.loads(path.read_text())
        recs = doc["recordings"]
        validated, validated_side = doc["root_csv_hashes"], doc["root_sidecar_hashes"]
        if not all(isinstance(v, dict) for v in validated.values()):
            raise KeyError("root_csv_hashes 不是 路徑→hash 對照表（舊格式）")
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f"拒絕訓練：驗證結果 {path} 無法讀取或格式過舊（{type(e).__name__}: {e}）。{hint}")
    uncovered = [s for s in sources if s not in doc.get("sources", [])]
    if uncovered:
        raise SystemExit(f"拒絕訓練：驗證結果沒有涵蓋來源 {', '.join(uncovered)}（只驗了 {', '.join(doc.get('sources', []))}）。{hint}")
    # 2026-10-03（fix round 3，I7）：沒做 source_identity（--no-identity）的驗證不能當訓練依據
    if not doc.get("identity", False):
        raise SystemExit(f"拒絕訓練：這份驗證沒有做 source_identity（CSV 是否真的從這支影片抽的、暖機位移）。{hint}（--no-sheets 可以，--no-identity 不行）")
    # I1／C3：訓練當下的「相對路徑→sha256」對照表（CSV 與 sidecar 兩份）必須與驗證時逐鍵逐值相同：
    # 新增、刪除、改內容、改名、互換、複製成新名字、sidecar 被改，一律拒絕
    cur = snapshot(roots, sources)
    for kind, was in (("csv", validated), ("sidecar", validated_side)):
        for s_ in sources:
            now, then = cur[kind][s_], was.get(s_, {})
            for rel in sorted(set(now) | set(then)):
                if now.get(rel) != then.get(rel):
                    raise SystemExit(f"拒絕訓練：驗證結果過期或被動過（validation stale or tampered）：{Path(roots[s_]) / rel}"
                                     f"（{kind}：{'驗證後新增' if rel not in then else '驗證後被刪除' if rel not in now else '內容與驗證時不同'}）。{hint}")
    cur = {s_: {str((Path(roots[s_]) / rel).resolve()): h for rel, h in cur["csv"][s_].items()} for s_ in sources}
    vt = path.stat().st_mtime
    # I2：驗證結果必須比 每份標註／影片連結／影像資料夾、每個 CSV 的 sidecar、所有相依程式碼 都新
    deps = [Path(x) for x in doc.get("inputs", [])] + [Path(p).with_suffix(".json") for s in sources for p in cur[s]] + \
           [Path(x) for x in (code_files if code_files is not None else CODE_FILES)]
    gone = [d for d in deps if _mtime(d) is None]
    if gone:
        raise SystemExit(f"拒絕訓練：驗證當時用到的檔案已不存在（例如 {gone[0]}），驗證結果過期。{hint}")
    newer = [d for d in deps if _mtime(d) > vt]
    if newer:
        raise SystemExit(f"拒絕訓練：驗證結果過期，有 {len(newer)} 個輸入（標註／影片連結／sidecar／程式碼）比它新（例如 {newer[0]}）。{hint}")
    srcs = set(sources)
    by_hash = {}                                  # 排除以 sha256 為鍵：改名搬移的檔案照樣被擋
    for r in recs:
        if r["source"] in srcs and r["status"] == "FAIL":
            why = "; ".join(f"{k}: {v['reason']}" for k, v in r["checks"].items() if v["status"] == "FAIL")
            by_hash[r["csv_sha256"]] = f"驗證結構性 FAIL（驗證排除）— {why}"
    review = load_review(review_path)
    rp = Path(review_path) if review_path else DEFAULT_REVIEW_JSON
    review_notes = []
    for it in review:
        hits = [r for r in recs if r["source"] in srcs and _match(it["file"], r)]
        if not hits:
            review_notes.append(f"  - 裁定 `{it['file']}` 在本次驗證裡找不到對應錄影（忽略）")
            continue
        for r in hits:
            tag = f"{it.get('who', '?')} {it.get('date', '?')}：{it.get('reason', '')}"
            if it["decision"] == "exclude":
                by_hash.setdefault(r["csv_sha256"], f"人工裁定排除（{tag}）")
                review_notes.append(f"  - `{r['stem']}`：exclude（{tag}）")
            elif r["status"] == "FAIL":
                review_notes.append(f"  - `{r['stem']}`：裁定 keep 但驗證為結構性 FAIL，**不可由裁定覆蓋**（{tag}）")
            else:
                review_notes.append(f"  - `{r['stem']}`：keep（{tag}）")
    exclude = {p: by_hash[h] for s in sources for p, h in cur[s].items() if h in by_hash}
    vsha = sha256_file(path)
    note = [f"- 驗證結果：`{path}`（產生於 {doc.get('generated_at', '?')}），涵蓋來源 {', '.join(doc.get('sources', []))}",
            f"- 驗證檔 sha256：`{vsha}`",
            f"- 人工裁定檔：`{rp}`（{'sha256 `' + sha256_file(rp) + '`' if rp.exists() else '不存在，沒有裁定'}）",
            f"- 排除訓練的檔案（驗證結構性 FAIL＋人工裁定 exclude）：{len(exclude)} 個"]
    note += [f"  - `{f}`：{w}" for f, w in sorted(exclude.items())]
    if review_notes:
        note += ["- 人工裁定紀錄："] + review_notes
    manual = [m for m in doc.get("manual_review", []) if m.get("source") in srcs]
    if manual:
        note += [f"- 需人工裁定的 WARN（**不由驗證閘門自動排除**，未裁定 exclude 者照常訓練）：{len(manual)} 筆"]
        note += [f"  - `{m['stem']}`：{m['why']}" for m in manual]
    for h in doc.get("holdout", []):
        note.append(f"- FL3D 官方 holdout {h['video']}：{'可評估' if h['will_evaluate'] else '**不會被評估**'}（{h['reason']}）")
    return {"exclude": exclude, "note": note, "validation_sha256": vsha, "skipped": False,
            "review_sha256": sha256_file(rp) if rp.exists() else None}


def apply_gate(validation_path, sources, roots: dict, skip: bool = False, code_files=None, review_path=None):
    """(exclude, note) 的簡化介面（測試與舊呼叫端用）；完整資訊用 apply_gate_full。"""
    g = apply_gate_full(validation_path, sources, roots, skip, code_files, review_path)
    return g["exclude"], g["note"]
