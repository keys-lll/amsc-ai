# 2026-10-05新增：Google Places API (New) 的 Nearby Search（附近搜尋）。
# 比喻：原本找店只問「OpenStreetMap 志工畫的地圖」（Overpass），台灣鄉鎮常常缺店、缺名字；
# 現在先問「Google 地圖」這個資料最齊的櫃台，櫃台關門（沒金鑰、配額用完、網路斷）才回頭問 OSM，
# OSM 也不行才翻抽屜裡事先抄好的清單（brain2/data/poi_fallback.json）。
#
# 金鑰只從環境變數 GOOGLE_PLACES_API_KEY 讀（由 load_dotenv 從 .env 載入，跟 cloud_client 同一套），
# 絕不寫進程式碼、不印出。沒有金鑰時 is_configured() 回 False，呼叫端整條 Google 路徑安靜跳過。
import os
import threading
import time

import requests
from dotenv import load_dotenv

load_dotenv()

GOOGLE_PLACES_URL = "https://places.googleapis.com/v1/places:searchNearby"
# FieldMask（欄位遮罩）＝只跟 Google 要這幾個欄位；沒列的欄位不回、也不計費到更貴的等級
FIELD_MASK = (
    "places.id,places.displayName,places.formattedAddress,places.location,places.currentOpeningHours.openNow"
)
# 我們內部的 POI 類型 → Google 的 includedTypes。沒列在這裡的類型（例如 bakery、atm）直接交給 OSM
GOOGLE_TYPES: dict[str, str] = {
    "fuel": "gas_station",
    "rest_area": "rest_stop",
    "toilets": "public_bathroom",
    "convenience": "convenience_store",
    "restaurant": "restaurant",
    "fast_food": "fast_food_restaurant",
    "cafe": "cafe",
    "clothes": "clothing_store",
    "pharmacy": "pharmacy",
    "supermarket": "supermarket",
}
# 2026-10-05實測：Google 的 rest_stop 類型在台中市區回了「三溫暖」——它把「休息」場所都算進去。
# 駕駛問休息站卻被導去三溫暖太離譜，所以 rest_area 只留名字像國道／省道休息站的
REST_AREA_NAME_HINTS = ("服務區", "休息站", "休息區", "Service Area", "Rest Area", "rest area", "service area")
SEARCH_RADIUS_METERS = 3000
MAX_RESULT_COUNT = 5
LANGUAGE_CODE = "zh-TW"
BREAKER_SECONDS = 120  # 失敗後 120 秒內不再打 Google（跟 OSM 的斷路器分開，互不影響）


class GooglePlacesUnavailable(Exception):
    """Google 這條路此刻不能用（沒金鑰／斷路器開著／HTTP 錯誤／429 配額／逾時）；呼叫端改走 OSM。"""


_breaker_until = 0.0
_live_lock = threading.Lock()  # 同一時間只打 1 個 Google 請求；逾時重試時別的請求還卡著就直接讓給 OSM／備援


def api_key() -> str | None:
    # 每次呼叫時才讀環境變數（不是 import 時），測試與 demo 現場補放金鑰都不用重開程式
    return os.environ.get("GOOGLE_PLACES_API_KEY") or None


def is_configured() -> bool:
    return api_key() is not None


def breaker_open() -> bool:
    return time.monotonic() < _breaker_until


def trip_breaker(reason: str = "") -> None:
    global _breaker_until
    was_open = breaker_open()
    _breaker_until = time.monotonic() + BREAKER_SECONDS
    if not was_open:
        suffix = f"（{reason}）" if reason else ""
        print(f"[poi] Google 斷路器開啟 {BREAKER_SECONDS} 秒：改用 OpenStreetMap／離線備援{suffix}")


def reset_state() -> None:
    global _breaker_until
    _breaker_until = 0.0


def build_request(
    poi_type: str, lat: float, lon: float, max_results: int = MAX_RESULT_COUNT, radius_meters: int = SEARCH_RADIUS_METERS
) -> tuple[dict, dict]:
    # 組出 (headers, body)。金鑰放在標頭 X-Goog-Api-Key，不放網址（網址容易被印進 log）
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key() or "",
        "X-Goog-FieldMask": FIELD_MASK,
    }
    body = {
        "includedTypes": [GOOGLE_TYPES[poi_type]],
        "maxResultCount": max_results,
        "rankPreference": "DISTANCE",  # 依距離排序（不是依熱門度）
        "locationRestriction": {
            "circle": {"center": {"latitude": lat, "longitude": lon}, "radius": float(radius_meters)}
        },
        "languageCode": LANGUAGE_CODE,
    }
    return headers, body


def parse_places(body: dict, lat: float, lon: float, poi_type: str | None = None) -> list[dict]:
    # 把 Google 回的 places 轉成跟 Overpass 候選同一種形狀：{"tags","lat","lon",...}，
    # 另外帶 name／address／open_now 三欄給口說句與導航用；最後依「離駕駛的距離」排序
    from brain2.nearby_stops_client import haversine_m  # 函式內 import：避免與 nearby_stops_client 互相 import

    results = []
    for place in body.get("places") or []:
        location = place.get("location") or {}
        p_lat, p_lon = location.get("latitude"), location.get("longitude")
        if p_lat is None or p_lon is None:
            continue  # 沒座標的點不能導航、也算不了距離，直接丟掉
        name = (place.get("displayName") or {}).get("text") or ""
        address = place.get("formattedAddress") or ""
        open_now = (place.get("currentOpeningHours") or {}).get("openNow")  # 沒營業時間資料＝None（不知道）
        if poi_type == "rest_area" and not any(h in name for h in REST_AREA_NAME_HINTS):
            continue  # 見 REST_AREA_NAME_HINTS：名字不像休息站的（三溫暖、汽車旅館）不算
        tags = {}
        if name:
            tags["name"] = name
        if address:
            tags["addr:full"] = address
        results.append(
            {
                "tags": tags,
                "lat": float(p_lat),
                "lon": float(p_lon),
                "source": "google",
                "name": name,
                "address": address,
                "open_now": open_now,
                "place_id": place.get("id"),
            }
        )
    if poi_type is not None:
        # 2026-10-05實測：Google 也有雜訊（「蝦皮店到店」被當超商、沒名字的「WC」廁所）。
        # 跟內建清單共用 poi_probe.clean_rows 同一套規則；改過名的（例如 WC → 附近公廁）同步回 tags
        from brain2.tools.poi_probe import clean_rows

        results = clean_rows(poi_type, results)
        for row in results:
            if row["name"]:
                row["tags"]["name"] = row["name"]
    results.sort(key=lambda c: haversine_m(lat, lon, c["lat"], c["lon"]))
    return results


def search_nearby(
    poi_type: str,
    lat: float,
    lon: float,
    timeout: float,
    max_results: int = MAX_RESULT_COUNT,
    radius_meters: int = SEARCH_RADIUS_METERS,
):
    # 成功：回 _Candidates（origin="google"、provider="google"），空的＝Google 說 3 公里內沒有。
    # 任何不能用的情況都丟 GooglePlacesUnavailable，讓呼叫端退回 OSM
    from brain2.nearby_stops_client import _Candidates

    if not is_configured():
        raise GooglePlacesUnavailable("沒有 GOOGLE_PLACES_API_KEY")
    if poi_type not in GOOGLE_TYPES:
        raise GooglePlacesUnavailable(f"Google 不支援的類型：{poi_type}")
    if breaker_open():
        raise GooglePlacesUnavailable("Google 斷路器開著")
    if not _live_lock.acquire(blocking=False):
        raise GooglePlacesUnavailable("已有另一個 Google 請求進行中")
    try:
        headers, body = build_request(poi_type, lat, lon, max_results, radius_meters)
        try:
            response = requests.post(GOOGLE_PLACES_URL, json=body, headers=headers, timeout=timeout)
        except Exception as error:  # 逾時、連線失敗
            trip_breaker(f"{type(error).__name__}")
            raise GooglePlacesUnavailable(f"Google 連線失敗：{type(error).__name__}") from error
        status = getattr(response, "status_code", 200)
        if status != 200:
            # 2026-10-16新增（決賽前診斷）：429 可能是「每分鐘太頻繁」「每日額度」「專案沒開 Places API (New)」
            # 「金鑰限制」四種之一，只看狀態碼分不出來；Google 的回應 JSON 會寫明原因，印前 200 字
            try:
                detail = (response.text or "")[:200].replace("\n", " ")
            except Exception:
                detail = ""
            print(f"[poi] Google Places HTTP {status}（{poi_type}）：{detail}")
            # 400＝這一次的請求內容有問題（例如某個類型 Google 不認得），不代表 Google 壞了，
            # 不開斷路器，免得一個類型害所有類型 120 秒都用不到 Google；其他（401/403 金鑰、429 配額、5xx）都開
            if status != 400:
                trip_breaker(f"HTTP {status}")
            else:
                print(f"[poi] Google 回 400（{poi_type}），這次改用 OpenStreetMap")
            raise GooglePlacesUnavailable(f"Google HTTP {status}")
        try:
            data = response.json()
        except Exception as error:  # 回 200 但不是 JSON（例如場地 Wi-Fi 登入頁）
            trip_breaker("回應不是 JSON")
            raise GooglePlacesUnavailable("Google 回應不是 JSON") from error
        candidates = _Candidates(parse_places(data if isinstance(data, dict) else {}, lat, lon, poi_type), "google")
        candidates.provider = "google"
        return candidates
    finally:
        _live_lock.release()
