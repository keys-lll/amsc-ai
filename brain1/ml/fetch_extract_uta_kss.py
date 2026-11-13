"""2026-10-03新增（疲勞程度層實驗）：UTA-RLDD 完整版「下載一支 → 抽特徵 → 驗證 → 永久刪影片」。

為什麼要邊下載邊刪：完整版約 96 GB，Mac 只剩約 20 GB。負責人 2026-10-03 明確同意「影片抽完特徵直接永久刪掉」，
刪除範圍只限 DOWNLOAD_DIR 底下、由本程式下載、且已寫出 CSV＋sidecar 的那一支影片。
標籤：檔名 0／5／10（UTA 由 KSS 轉換：0＝KSS 1–3 清醒、5＝KSS 6–7 有點累、10＝KSS 8–9 很睏），存成 kss0／kss5／kss10。
可重跑：CSV＋sidecar 已存在就跳過（斷線、關機後再執行會接著做）。
"""
import csv
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.extract_features import extract_one  # 和車上、其他資料集同一條抽特徵路徑

DATASET = "rishab260/uta-reallife-drowsiness-dataset"
DOWNLOAD_DIR = Path.home() / "Downloads" / "UTA-RLDD-stream"          # 暫放影片的地方（只會有一支）
OUT_DIR = ROOT / "ml" / "data" / "features_uta_kss"                   # 特徵 CSV 永久保存處
LOG = OUT_DIR / "_progress.jsonl"                                      # 每支一行：成功／失敗、幀數、sha256
MIN_FREE_GB = 4.0                                                      # 剩餘空間低於這個就停，避免把硬碟塞爆
MAX_SECONDS = 900.0                                                    # 每支最多抽 15 分鐘（UTA 約 10 分鐘，避免超長檔拖時間）


def list_files(api):
    """分頁列出所有影片檔（一次最多 200 筆，要跟著 next_page_token 翻頁）。"""
    files, token = [], None
    while True:
        res = api.dataset_list_files(DATASET, page_token=token, page_size=200)
        files += [f.name for f in res.files]
        token = getattr(res, "next_page_token", None) or getattr(res, "nextPageToken", None)
        if not token:
            break
    vids = [f for f in files if Path(f).suffix.lower() in (".mov", ".mp4", ".m4v", ".avi")]
    return sorted(vids, key=lambda f: (Path(f).parent.name, Path(f).stem))


def free_gb() -> float:
    return shutil.disk_usage(Path.home()).free / 1e9


def log(entry: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:   # 單行 append，多程序並寫也不會交錯
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def csv_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in csv.reader(fh)) - 1   # 扣掉表頭


def remove_video(path: Path) -> None:
    # 負責人同意的永久刪除：只刪 DOWNLOAD_DIR 底下的檔（多一道保險，路徑不在下載區就拒絕）
    path = path.resolve()
    if DOWNLOAD_DIR.resolve() not in path.parents:
        raise RuntimeError(f"拒絕刪除下載區以外的檔案：{path}")
    path.unlink(missing_ok=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)     # 並行：第幾份（0 起算）
    ap.add_argument("--nshards", type=int, default=1)   # 並行：總共切幾份；第 i 份只做 index % n == i 的影片
    a = ap.parse_args()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    vids = list_files(api)
    print(f"共 {len(vids)} 支影片", flush=True)
    for i, rel in enumerate(vids, 1):
        if (i - 1) % a.nshards != a.shard:
            continue
        subj, level = Path(rel).parent.name, Path(rel).stem          # 例：01, 10
        if level not in ("0", "5", "10"):
            log({"file": rel, "status": "skip_unknown_level"}); continue
        out = OUT_DIR / subj
        csv_path, side = out / f"{level}.csv", out / f"{level}.json"
        if csv_path.exists() and side.exists():
            continue                                                  # 已做過
        if free_gb() < MIN_FREE_GB:
            print(f"[stop] 剩餘空間 {free_gb():.1f} GB < {MIN_FREE_GB}，停止", flush=True); break
        dest = DOWNLOAD_DIR / f"{subj}_{level}"   # 每支影片獨立暫存夾：多支並行時，清檔不會刪到別支
        dest.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            api.dataset_download_file(DATASET, rel, path=str(dest), force=True, quiet=True)
            name = Path(rel).name
            z = dest / f"{name}.zip"
            if z.exists():                                            # 單檔下載有時包成 zip
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(dest)
                z.unlink()
            video = dest / name
            if not video.exists():
                raise FileNotFoundError(f"下載後找不到 {video}")
            # 存檔名統一用等級（0／5／10），副檔名不同不影響
            frames = extract_one(video, out, f"kss{level}", subj, MAX_SECONDS)
            produced = out / f"{video.stem}.csv"
            if not frames or not produced.exists():
                raise RuntimeError("抽特徵沒有輸出")
            rows = csv_rows(produced)
            meta = json.loads((out / f"{video.stem}.json").read_text(encoding="utf-8"))
            if rows != frames:                                         # CSV 列數要等於處理的幀數
                raise RuntimeError(f"CSV 列數 {rows} ≠ 幀數 {frames}")
            log({"file": rel, "subject": subj, "level": level, "status": "ok", "frames": frames,
                 "seconds": meta.get("seconds"), "fps": meta.get("source_fps"), "video_sha256": meta.get("video_sha256"),
                 "video_size": meta.get("video_size"), "elapsed_s": round(time.time() - t0, 1)})
            print(f"[{i}/{len(vids)}] {subj}/{level} ok {frames} 幀 {time.time()-t0:.0f}s 剩 {free_gb():.1f} GB", flush=True)
        except Exception as exc:                                       # 失敗也要記錄，之後可重下
            log({"file": rel, "subject": subj, "level": level, "status": "fail", "error": repr(exc)[:300]})
            print(f"[{i}/{len(vids)}] {subj}/{level} FAIL {exc!r}"[:300], flush=True)
        finally:
            for f in dest.glob("*"):                                   # 不論成敗都清掉這支影片（同意的永久刪除）
                if f.is_file():
                    remove_video(f)
    print("全部完成", flush=True)


if __name__ == "__main__":
    main()
