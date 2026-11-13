"""2026-10-05新增：用 Google Places 重新產生內建（離線）店家清單 brain2/data/poi_fallback.json。

比喻：考試前先把「可能會被問的附近店家」抄在小抄上；demo 當天網路全斷時判斷端就翻這張小抄。
原本小抄是用 OpenStreetMap 抄的（缺很多店），現在改用 Google 抄。

用法（在 repo 根目錄）：
    .venv/bin/python tools/build_poi_fallback.py

規則：
- 只有環境有 GOOGLE_PLACES_API_KEY（.env 會自動載入）才執行；沒有就印「沒有金鑰，跳過」並保留舊檔。
- 執行前先把舊檔備份成 brain2/data/poi_fallback.osm-backup.json；那個檔已經存在（＝最原始的 OSM 版）就不動它，
  改把這次的舊檔另存成 poi_fallback.<時間>.bak.json。
- 每個既有 key 座標 × 每個 Google 支援的類型各查一次（半徑 3000 公尺、每類最多 15 筆），
  輸出格式跟舊檔一樣，每筆多一欄 provider:"google"。某類型查詢失敗就保留舊檔該類型的資料。
- 金鑰絕不印出。
"""
import json
import os
import shutil
import sys
import time

# 讓 `python tools/build_poi_fallback.py` 直接執行時也 import 得到 brain2（把 repo 根目錄加進搜尋路徑）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from brain2 import google_places  # noqa: E402  （要先改 sys.path 才 import 得到）
from brain2 import nearby_stops_client as nsc  # noqa: E402
from brain2.tools.poi_probe import clean_rows  # noqa: E402  （跟舊的 OSM 種子共用同一套雜訊過濾）

MAX_PER_TYPE = 15
RADIUS_METERS = 3000
REQUEST_TIMEOUT_SECONDS = 10
BACKUP_PATH = os.path.join(os.path.dirname(nsc.FALLBACK_PATH), "poi_fallback.osm-backup.json")


def backup_old_file(src: str = nsc.FALLBACK_PATH, backup: str = BACKUP_PATH) -> str | None:
    # 第一次執行：把舊的 OSM 版複製成 poi_fallback.osm-backup.json。
    # 之後再執行：osm-backup 已經是「最原始的 OSM 版」，絕不動它；這次的舊檔（上一版 Google 版）
    # 另存成加時間戳的備份，總之沒有任何一版會被直接蓋掉（要清就自己用 trash 丟垃圾桶）
    if not os.path.exists(src):
        return None
    if os.path.exists(backup):
        backup = os.path.join(
            os.path.dirname(backup), f"poi_fallback.{time.strftime('%Y%m%d-%H%M%S')}.bak.json"
        )
    shutil.copy2(src, backup)
    return backup


def entries_from_candidates(candidates, poi_type: str) -> list[dict]:
    # Google 候選點 → 舊檔同格式的條目（name/lat/lon/type）＋ provider
    out = []
    for c in list(candidates)[:MAX_PER_TYPE]:
        name = c.get("name") or c.get("tags", {}).get("name")
        if not name or c.get("lat") is None or c.get("lon") is None:
            continue
        out.append({"name": name, "lat": c["lat"], "lon": c["lon"], "type": poi_type, "provider": "google"})
    return clean_rows(poi_type, out)


def build(old: dict, search=None) -> tuple[dict, int]:
    # 回傳 (新內容, 成功查詢數)。search 預設是真的 Google 查詢，測試可換成假的
    search = search or (
        lambda t, la, lo: google_places.search_nearby(
            t, la, lo, timeout=REQUEST_TIMEOUT_SECONDS, max_results=MAX_PER_TYPE, radius_meters=RADIUS_METERS
        )
    )
    new: dict = {}
    ok = 0
    for key, old_entry in old.items():
        lat, lon = (float(x) for x in key.split(","))
        new[key] = {}
        for poi_type in google_places.GOOGLE_TYPES:
            google_places.reset_state()  # 一個類型失敗（例如 400）不要拖累後面的類型
            try:
                candidates = search(poi_type, lat, lon)
            except google_places.GooglePlacesUnavailable as error:
                print(f"[build] {key} {poi_type} 失敗：{error}；保留舊資料")
                new[key][poi_type] = (old_entry or {}).get(poi_type, [])
                continue
            new[key][poi_type] = entries_from_candidates(candidates, poi_type)
            ok += 1
            print(f"[build] {key} {poi_type}: {len(new[key][poi_type])} 筆")
        # 舊檔有、但 Google 不支援的類型（理論上沒有）照抄，不讓資料憑空消失
        for poi_type, entries in (old_entry or {}).items():
            new[key].setdefault(poi_type, entries)
    return new, ok


def main() -> int:
    if not google_places.is_configured():
        print("沒有金鑰，跳過（保留舊的 brain2/data/poi_fallback.json）")
        return 0
    old = nsc.load_fallback()
    if not old:
        print("舊檔不存在或壞掉，不知道要查哪些座標，跳過")
        return 1
    backup = backup_old_file()
    print(f"[build] 舊檔已備份到 {backup}")
    new, ok = build(old)
    if ok == 0:
        print("[build] 全部查詢都失敗，不覆寫舊檔")
        return 1
    tmp = nsc.FALLBACK_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(new, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, nsc.FALLBACK_PATH)  # 寫完才一次換上，寫到一半中斷也不會留下壞檔
    print(f"[build] 完成：{ok} 次查詢成功，已寫入 {nsc.FALLBACK_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
