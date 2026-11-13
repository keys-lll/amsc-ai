"""Demo 當天檢查用：python -m brain2.tools.poi_probe [--seed]

2026-10-03新增（POI 備援）：
  * 逐一探測每個 Overpass 鏡像站（用 app 實際送的標頭與查詢），印出 HTTP 狀態與耗時
  * 印出預設座標（app 保底座標＋HMI 測試頁預設座標）在離線備援檔裡各類型有幾筆
  * --clean：不連網，只把現有備援檔過一次雜訊過濾（見 clean_rows）
  * --seed：用「第一個可用的鏡像站」重新查詢並覆寫 brain2/data/poi_fallback.json
    （為什麼需要：demo 場地換了、或想更新資料時，在網路好的地方跑一次就好）
"""
import json
import sys
import time

import requests

from brain2 import nearby_stops_client as nsc

# app 保底座標＋hmi_test/dashboard.html 預設座標（都取四捨五入 3 位，跟快取 key 一致）
DEMO_LOCATIONS = [(23.697, 120.522), (24.148, 120.674)]
SEED_TYPES = ("rest_area", "convenience", "fuel", "toilets")
SEED_RADIUS_M = 3000
SEED_MAX_PER_TYPE = 15  # 每類型只留最近的 N 筆，檔案小、查起來快


# 2026-10-03修正（最終體檢 Job 1 Minor）：種子檔雜訊過濾。實測種子裡有「蝦皮店到店」（取件櫃不是超商）、
# 「中油液化石油氣」（LPG 站，一般汽車加不了油）、被標成加油站的 7-Eleven、沒名字的廁所（唸出來會變
# 「最近的廁所是附近的廁所」）、英文「Public toilet」。一律在這裡擋掉／改名，重新產生與離線清理共用同一套規則
NOT_A_STORE_WORDS = ("蝦皮", "店到店", "取件", "智取", "寄件", "包裹", "液化石油氣", "LPG", "瓦斯", "洗衣")
CONVENIENCE_CHAINS = ("7-Eleven", "7-ELEVEN", "統一超商", "全家", "FamilyMart", "萊爾富", "Hi-Life", "OK超商", "OK mart")
UNNAMED_TOILET_NAME = "附近公廁"


def _is_generic_name(name: str) -> bool:
    # 「附近的XX」是 app 自己補的預設名；英文泛稱（Public toilet / Toilet / WC）也算沒名字
    return name.startswith("附近的") or name.strip().lower() in ("public toilet", "toilet", "toilets", "wc", "restroom")


def clean_rows(poi_type: str, rows: list[dict]) -> list[dict]:
    cleaned = []
    seen = set()
    for row in rows:
        name = row.get("name", "")
        if any(word in name for word in NOT_A_STORE_WORDS):
            continue
        if poi_type == "fuel" and any(chain in name for chain in CONVENIENCE_CHAINS):
            continue  # 超商被誤標成加油站
        if poi_type == "toilets" and (not name or _is_generic_name(name)):
            row = {**row, "name": UNNAMED_TOILET_NAME}
        # 同名且幾乎同一點（約 30 公尺內）的重複標註只留一筆
        spot = (row["name"], round(row["lat"], 4), round(row["lon"], 4))
        if spot in seen:
            continue
        seen.add(spot)
        cleaned.append(row)
    return cleaned


def clean_seed(data: dict) -> dict:
    return {key: {t: clean_rows(t, rows) for t, rows in entry.items()} for key, entry in data.items()}


def build_query(poi_type: str, lat: float, lon: float, radius: int, limit: str = "5") -> str:
    fragment, _label = nsc._POI_QUERIES[poi_type]
    return "[out:json];\n" + fragment.format(radius=radius, lat=lat, lon=lon) + f"\nout body {limit};"


def probe_mirror(url: str, timeout: float = nsc.MIRROR_TIMEOUT_SECONDS) -> dict:
    # 用跟 app 完全一樣的方式（POST data=、同樣標頭）打一次，量耗時
    lat, lon = DEMO_LOCATIONS[0]
    started = time.monotonic()
    try:
        resp = requests.post(
            url,
            data={"data": build_query("convenience", lat, lon, 2000)},
            headers=nsc.OVERPASS_HEADERS,
            timeout=timeout,
        )
        ok = resp.status_code == 200 and "elements" in resp.json()
        return {"url": url, "ok": ok, "status": resp.status_code, "seconds": round(time.monotonic() - started, 2)}
    except Exception as error:
        return {
            "url": url, "ok": False, "status": type(error).__name__,
            "seconds": round(time.monotonic() - started, 2),
        }


def fallback_coverage(seeds: dict | None = None) -> dict:
    seeds = nsc.load_fallback() if seeds is None else seeds
    coverage = {}
    for lat, lon in DEMO_LOCATIONS:
        key = f"{lat:.3f},{lon:.3f}"
        entry = seeds.get(key, {})
        coverage[key] = {t: len(entry.get(t, [])) for t in SEED_TYPES}
    return coverage


def seed(url: str, path: str = nsc.FALLBACK_PATH) -> dict:
    data = {}
    for lat, lon in DEMO_LOCATIONS:
        entry = {}
        for poi_type in SEED_TYPES:
            # 公共鏡像站偶發逾時（實測 overpass-api.de 約三次有一次），單筆查詢最多重試 5 次
            for attempt in range(5):
                try:
                    resp = requests.post(
                        url,
                        data={"data": build_query(poi_type, lat, lon, SEED_RADIUS_M, "100")},
                        headers=nsc.OVERPASS_HEADERS,
                        timeout=30,
                    )
                    resp.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(3)
            rows = []
            for e in resp.json()["elements"]:
                if e.get("lat") is None or e.get("lon") is None:
                    continue
                tags = e.get("tags", {})
                name = tags.get("name") or (
                    UNNAMED_TOILET_NAME if poi_type == "toilets" else f"附近的{nsc._POI_QUERIES[poi_type][1]}"
                )
                if tags.get("branch"):
                    name += f"（{tags['branch']}）"
                rows.append({"name": name, "lat": e["lat"], "lon": e["lon"], "type": poi_type})
            rows = clean_rows(poi_type, rows)  # 先過濾再排序截斷，才不會被雜訊佔掉名額
            rows.sort(key=lambda r: nsc.haversine_m(lat, lon, r["lat"], r["lon"]))
            entry[poi_type] = rows[:SEED_MAX_PER_TYPE]
            time.sleep(1)  # 對公共鏡像站客氣一點，避免被限流
        data[f"{lat:.3f},{lon:.3f}"] = entry
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return data


def main(argv: list[str]) -> int:
    if "--clean" in argv:
        # 不連網：只把現有種子檔過一次 clean_seed（沒網路時也能整理）
        with open(nsc.FALLBACK_PATH, encoding="utf-8") as f:
            cleaned = clean_seed(json.load(f))
        with open(nsc.FALLBACK_PATH, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, ensure_ascii=False, indent=1)
        print(f"已清理 {nsc.FALLBACK_PATH}")
        return 0
    results = [probe_mirror(u) for u in nsc.OVERPASS_URLS]
    print("Overpass 鏡像站（順序＝實際嘗試順序，可用 OVERPASS_MIRRORS 調整）：")
    for r in results:
        print(f"  {'OK  ' if r['ok'] else 'FAIL'} {r['url']}  status={r['status']}  {r['seconds']}s")
    if "--seed" in argv:
        # 探測剛好失敗不代表鏡像站不能用（會偶發逾時），seed 本身有重試，所以探測全失敗時退而求其次用第一個
        working = next((r["url"] for r in results if r["ok"]), nsc.OVERPASS_URLS[0])
        try:
            seed(working)
        except requests.RequestException as error:
            print(f"重新產生備援資料失敗（{type(error).__name__}），保留原檔")
            return 1
        print(f"已用 {working} 重新產生 {nsc.FALLBACK_PATH}")
    print("離線備援資料（各預設座標，類型：筆數）：")
    for key, counts in fallback_coverage().items():
        print(f"  {key}  " + "  ".join(f"{t}={n}" for t, n in counts.items()))
    return 0 if any(r["ok"] for r in results) else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
