import json
import math
import os
import threading
import time

import requests

from brain2 import google_places

# 2026-09-29改：這是「沒有真實GPS時」的保底座標（雲科大附近），
# 不再是唯一的座標來源——find_nearest_poi 現在可以接受呼叫方傳入
# 真實的 lat/lon（例如HMI測試頁用瀏覽器定位抓到的使用者目前位置），
# 沒有傳的話才退回這組寫死的座標
LATITUDE = 23.6969
LONGITUDE = 120.5219

# 2026-09-22 實測：Overpass 官方主伺服器（overpass-api.de）從這個網路完全連不上
# （連首頁都被拒絕，406，應該是共用IP被封鎖，不是查詢語法問題）；
# 另一個候選鏡像 overpass.kumi.systems 完全連不上（連續3次都逾時）；
# 改用 maps.mail.ru 這個鏡像站，實測約3次成功2次，成功時回傳雲林斗六附近真實的超商資料
OVERPASS_URL = "https://maps.mail.ru/osm/tools/overpass/api/interpreter"

# 2026-09-29新增：原本只查超商，後來加了加油站/休息站，現在再擴充成一份
# 涵蓋更多常見類別的對照表——用OSM（OpenStreetMap，開放地圖資料庫）的
# 標準標籤，一種POI（Point of Interest，地圖興趣點）對應一種Overpass
# 查詢片段＋中文名稱。這不是「每一種可能的店家都涵蓋」，是把開車途中
# 常見會想找的類型盡量列進來；沒列到的類型 detect_poi_query 會回傳None，
# AI會照原本的限制老實說沒有資料，不會憑空亂查一個不存在的類型
_POI_QUERIES: dict[str, tuple[str, str]] = {
    "convenience": ('node["shop"="convenience"](around:{radius},{lat},{lon});', "超商"),
    "fuel": ('node["amenity"="fuel"](around:{radius},{lat},{lon});', "加油站"),
    "rest_area": (
        '(\n'
        '  nwr["highway"="services"](around:{radius},{lat},{lon});\n'
        '  nwr["highway"="rest_area"](around:{radius},{lat},{lon});\n'
        '  nwr["amenity"="rest_area"](around:{radius},{lat},{lon});\n'
        ');',
        "休息站",
    ),
    "restaurant": ('node["amenity"="restaurant"](around:{radius},{lat},{lon});', "餐廳"),
    "fast_food": ('node["amenity"="fast_food"](around:{radius},{lat},{lon});', "早餐店/速食店"),
    "cafe": ('node["amenity"="cafe"](around:{radius},{lat},{lon});', "咖啡廳"),
    "clothes": ('node["shop"="clothes"](around:{radius},{lat},{lon});', "服飾店"),
    "pharmacy": ('node["amenity"="pharmacy"](around:{radius},{lat},{lon});', "藥局"),
    "supermarket": ('node["shop"="supermarket"](around:{radius},{lat},{lon});', "超市"),
    "bakery": ('node["shop"="bakery"](around:{radius},{lat},{lon});', "麵包店"),
    "parking": ('node["amenity"="parking"](around:{radius},{lat},{lon});', "停車場"),
    "hospital": ('node["amenity"="hospital"](around:{radius},{lat},{lon});', "醫院"),
    "bank": ('node["amenity"="bank"](around:{radius},{lat},{lon});', "銀行"),
    "atm": ('node["amenity"="atm"](around:{radius},{lat},{lon});', "提款機"),
    "toilets": ('node["amenity"="toilets"](around:{radius},{lat},{lon});', "廁所"),
}


def _describe_poi(tags: dict, label: str) -> str:
    # name 是品牌/地點名稱（例如「全家便利商店」「國道三號中山服務區」），
    # branch 是分店名（例如「斗六保明店」）。地址優先用addr:full（完整地址
    # 一次寫好），沒有的話改組合addr:city+addr:street+addr:housenumber——
    # 2026-09-29新增這段fallback：實測發現有些地點（例如加油站）只填了
    # addr:full以外的個別地址欄位，原本只看addr:full會漏掉這些其實存在
    # 的地址資訊，白白讓使用者以為「查不到地址」
    name = tags.get("name", f"附近的{label}")
    branch = tags.get("branch", "")
    address = tags.get("addr:full", "")
    if not address:
        parts = [
            tags.get("addr:city", ""),
            tags.get("addr:street", ""),
            tags.get("addr:housenumber", ""),
        ]
        address = "".join(p for p in parts if p)

    description = name
    if branch:
        description += f"（{branch}）"
    if address:
        description += f"，地址：{address}"
    return description



def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    # 2026-10-02新增（導航）：球面兩點距離（公尺）。Overpass 只給座標不給距離，
    # 而且 "out body 5" 回的 5 筆不保證依距離排序，所以自己算、自己挑最近的
    earth_radius_m = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * earth_radius_m * math.asin(math.sqrt(a))



# ---------------------------------------------------------------------------
# 2026-10-03修正（終審 I-5／駕駛實測）：三條查詢路徑（字串版 find_nearest_poi、結構化
# find_nearest_poi_record、背景預抓 refresh_context_once）原本各有各的快取，key 還包含
# timeout／max_attempts，所以預抓暖到的資料「最近的超商」用不到、同一個問題前後回不同答案。
# 現在統一成一份快取：key＝(類型, 四捨五入座標)，三條路徑共用；快取存的是 Overpass 回來的
# 候選點（含 tags、座標），字串版與結構化版都從同一份挑「最近的」，所以答案一致。
# ---------------------------------------------------------------------------
# 2026-10-03新增（POI 備援）：實測（家裡/這個網路）maps.mail.ru、overpass.kumi.systems 逾時，
# overpass-api.de 對「沒帶 User-Agent/Accept 的裸請求」回 406（官方禁止匿名預設 UA），
# 帶上正確標頭就回 200（約 1.3 秒）。所以：(1) 每個請求都帶標頭；(2) 預設把 overpass-api.de 排第一；
# (3) demo 當天網路不同，可用環境變數 OVERPASS_MIRRORS（逗號分隔）不改程式碼就換順序
DEFAULT_OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
OVERPASS_HEADERS = {
    "User-Agent": "amsc-cabin-ai/1.0 (hackathon; contact in README)",
    "Accept": "application/json",
}


def mirrors_from_env(raw: str | None = None) -> list[str]:
    # 沒設或設成空字串就用預設；去掉空白與空項目，避免多打一個逗號就多出一個空網址
    raw = os.environ.get("OVERPASS_MIRRORS", "") if raw is None else raw
    urls = [u.strip() for u in raw.split(",") if u.strip()]
    return urls or list(DEFAULT_OVERPASS_URLS)


OVERPASS_URLS = mirrors_from_env()
OVERPASS_URL = OVERPASS_URLS[0]  # 舊名稱保留，給還在引用的地方
MIRROR_TIMEOUT_SECONDS = 5  # 每個鏡像站最多等幾秒
CACHE_TTL_SECONDS = 300  # 有結果的快取 5 分鐘
# 2026-10-03修正（最終體檢 M3）：空結果也快取 300 秒（原本 30 秒）。demo 兩個座標附近 rest_area 本來就
# 查不到，30 秒過期後幾乎每次 need_rest 都得現場再查一次，鏡像站一慢就耗光 3 秒等待上限。
# 300 秒＝跟背景預抓間隔一樣；真有新店最多晚 5 分鐘才看到，比每次都卡 3 秒划算
EMPTY_CACHE_TTL_SECONDS = 300
BREAKER_SECONDS = 120  # 失敗／逾時後這麼久內不再現場查（跟 Gemini 斷路器同一個思路）
# 2026-10-16新增（決賽前診斷）：Google Places 的「每日額度」被打爆（HTTP 429 SearchNearbyRequest per day）。
# 真因：背景預抓每 300 秒一輪、三個 Google 支援的類型，而 Google 結果跟 OSM 一樣只快取 300 秒，
# 所以每一輪都真的打 Google，一天 864 次、掛一週就爆。超商／加油站不會 5 分鐘就搬家，
# Google 的結果改留 30 分鐘：同座標一天最多 144 次，落在免費額度內；駕駛開到新座標時快取鍵不同，照樣即時查
GOOGLE_CACHE_TTL_SECONDS = 1800


class _Candidates(tuple):
    # 2026-10-03新增（最終體檢 M5）：候選點 tuple 多帶一個 origin（"cache"／"live"／"fallback"），
    # 讓 /respond 的決策 log 看得出這次的 POI 是現場查的、快取的、還是離線備援。
    # 它仍然是 tuple（長度、迭代、空值判斷都不變），快取裡存的還是普通 tuple
    origin = "live"
    # 2026-10-05新增（Google Places）：provider＝資料「從哪家地圖來」（"google"／"osm"／"fallback"），
    # 跟 origin（現場查／快取／備援）是兩件事：快取命中時 origin="cache"，但 provider 仍記得當初是誰查的
    provider = "osm"

    def __new__(cls, items=(), origin="live", provider="osm"):
        obj = super().__new__(cls, items)
        obj.origin = origin
        obj.provider = provider
        return obj


class _PoiText(str):
    # 2026-10-03新增（修正輪）：口說版 POI 句子（字串）多帶 origin（"cache"／"live"／"fallback"），
    # 讓開放問答的決策 log 也看得到 POI 來源；它仍然是普通的 str
    origin = "live"
    provider = "osm"  # 2026-10-05新增：google／osm／fallback


class OverpassUnavailable(Exception):
    """斷路器開著、或別的請求正在打 Overpass（同時間只打 1 個）時，現場查詢直接放棄。"""


class _PoiCache:
    # 內建 dict＋鎖。cache_clear() 沿用 lru_cache 的名字（既有測試用它清快取），
    # 並一併重置斷路器與鏡像輪替狀態，讓每個測試從乾淨狀態開始
    def __init__(self):
        self._data: dict = {}
        self._lock = threading.Lock()

    def get(self, key):
        # 2026-10-03修正（fix round 2, M-b）：條目有過期時間（有結果 5 分鐘、空結果 30 秒），
        # 背景每 5 分鐘預抓才真的會更新，Overpass 偶發回空也不會永久記成「附近沒有」
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            value, expires = entry
            if time.monotonic() >= expires:
                del self._data[key]
                return None
            return value

    def put(self, key, value, ttl=None):
        if ttl is None:
            ttl = CACHE_TTL_SECONDS if value else EMPTY_CACHE_TTL_SECONDS
        with self._lock:
            self._data[key] = (value, time.monotonic() + ttl)

    def cache_clear(self):
        with self._lock:
            self._data.clear()
        reset_overpass_state()
        google_places.reset_state()  # 2026-10-05新增：Google 斷路器也一併歸零
        global _last_provider
        _last_provider = "none"


_poi_cache = _PoiCache()
# 2026-10-05新增（Google Places）：最近一次「成功拿到候選點」的來源，給 /status 的 poi_provider 用
_last_provider = "none"


def last_provider() -> str:
    return _last_provider


def _cache_key(provider: str, poi_type: str, lat_rounded: float, lon_rounded: float) -> tuple:
    # 2026-10-05修正（Google Places）：快取 key 加上來源。Google 查到 5 家、OSM 查到 2 家，
    # 如果共用同一個 key，後寫的會蓋掉先寫的，同一個問題前後回答不同；分開存就不會互相覆蓋
    return (provider, poi_type, lat_rounded, lon_rounded)
_find_nearest_poi_cached = _poi_cache  # 舊名稱保留（tests/test_nearby_stops_client.py 用 .cache_clear()）
_find_poi_candidates_cached = _poi_cache

_breaker_until = 0.0
_mirror_start = 0
_live_lock = threading.Lock()  # 同一時間只讓 1 個現場請求打 Overpass，避免被鏡像站限流


def reset_overpass_state() -> None:
    global _breaker_until, _mirror_start, _breaker_announced
    _breaker_until = 0.0
    _breaker_announced = False
    _mirror_start = 0


# 2026-10-03修正（最終體檢 M5）：斷路器開／關都印一行，demo 時看終端機就知道「為什麼現在用備援」。
# _breaker_announced 記住「已經印過開了」，避免同一段期間重複洗版，也讓「自然過期」只印一次關閉
_breaker_announced = False


def trip_breaker(reason: str = "") -> None:
    global _breaker_until, _breaker_announced
    was_open = breaker_open()
    _breaker_until = time.monotonic() + BREAKER_SECONDS
    if not was_open:
        _breaker_announced = True
        suffix = f"（{reason}）" if reason else ""
        print(f"[poi] 斷路器開啟 {BREAKER_SECONDS} 秒：停止現場查詢 Overpass，改用快取／離線備援{suffix}")


def _close_breaker(why: str) -> None:
    global _breaker_until, _breaker_announced
    _breaker_until = 0.0
    if _breaker_announced:
        _breaker_announced = False
        print(f"[poi] 斷路器關閉（{why}）：恢復現場查詢 Overpass")


def breaker_open() -> bool:
    is_open = time.monotonic() < _breaker_until
    if not is_open and _breaker_announced:
        _close_breaker("到期")
    return is_open


def _fetch_candidates(
    poi_type: str, lat_rounded: float, lon_rounded: float, radius_meters: int, timeout: int, max_attempts: int
) -> tuple:
    # 回傳候選點 tuple（每個是 {"tags","lat","lon"}），空 tuple＝附近沒有。
    # 順序：快取 → 斷路器 → 單一現場請求（鏡像站輪替，每站 min(timeout,5) 秒）
    global _breaker_until, _mirror_start
    if poi_type not in _POI_QUERIES:
        raise ValueError(f"不支援的POI類型：{poi_type}")
    key = _cache_key("osm", poi_type, lat_rounded, lon_rounded)
    hit = _poi_cache.get(key)
    if hit is not None:
        return _Candidates(hit, "cache", "osm")
    if breaker_open():
        raise OverpassUnavailable("Overpass 斷路器開著，暫不現場查詢")
    if not _live_lock.acquire(blocking=False):
        raise OverpassUnavailable("已有另一個 Overpass 請求進行中")
    try:
        hit = _poi_cache.get(key)  # 等鎖期間別人可能已經填好
        if hit is not None:
            return _Candidates(hit, "cache", "osm")
        query_fragment, _label = _POI_QUERIES[poi_type]
        effective_radius = max(radius_meters, 25000) if poi_type == "rest_area" else radius_meters
        query = (
            "[out:json];\n"
            + query_fragment.format(radius=effective_radius, lat=lat_rounded, lon=lon_rounded)
            + "\nout center 10;"
        )
        last_error: Exception | None = None
        per_try = min(timeout, MIRROR_TIMEOUT_SECONDS)
        for attempt in range(max(1, max_attempts)):
            index = (_mirror_start + attempt) % len(OVERPASS_URLS)
            try:
                response = requests.post(
                    OVERPASS_URLS[index], data={"data": query}, headers=OVERPASS_HEADERS, timeout=per_try
                )
                response.raise_for_status()
                body = response.json()
                elements = body["elements"]
            except Exception as error:
                last_error = error
                # 2026-10-16新增（決賽前診斷）：原本只印錯誤類別看不出是哪一站、幾號錯誤；
                # 這裡多印「站名＋HTTP 狀態碼（有的話）」，才能分辨是鏡像站過載（504/429）、
                # 擋 UA（406）還是這個網路根本連不出去（Timeout/ConnectionError）
                status = getattr(getattr(error, "response", None), "status_code", None)
                host = OVERPASS_URLS[index].split("/")[2]
                print(f"[poi] 鏡像站 {host} 失敗：{type(error).__name__}" + (f" HTTP {status}" if status else ""))
                continue
            candidates = tuple(
                {
                    "tags": e.get("tags", {}),
                    "lat": e.get("lat") if e.get("lat") is not None else (e.get("center") or {}).get("lat"),
                    "lon": e.get("lon") if e.get("lon") is not None else (e.get("center") or {}).get("lon"),
                }
                for e in elements
            )
            # 回 200 但帶 remark（鏡像站過載／查詢被截斷）且內容是空的，不是真的「附近沒有」，不快取
            if candidates or not body.get("remark"):
                _poi_cache.put(key, candidates)
            _mirror_start = index  # 這站可用，下次先從它開始
            _close_breaker("現場查詢成功")
            return _Candidates(candidates, "live", "osm")
        # 所有鏡像站都失敗：開斷路器，把最後一次的錯誤往外丟讓呼叫端優雅降級
        trip_breaker(f"所有鏡像站失敗，最後錯誤 {type(last_error).__name__}")
        raise last_error
    finally:
        _live_lock.release()


# ---------------------------------------------------------------------------
# 2026-10-03新增（POI 備援）：離線種子資料。demo 當天若所有鏡像站都連不上（或斷路器開著），
# 「最近的休息站/超商」不能整個壞掉，所以事先在網路好的時候查好 demo 座標附近 3 公里的
# 休息站/超商/加油站/廁所，存成 brain2/data/poi_fallback.json（key＝四捨五入 3 位的 "lat,lon"）。
# 只在「現場查詢失敗」時才用，而且駕駛位置離任何種子點超過 FALLBACK_MAX_KM 就不用
# （在別的城市回一家幾十公里外的店比誠實說查不到更糟）。備援結果不進快取，網路一恢復就用真資料。
# ---------------------------------------------------------------------------
FALLBACK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "poi_fallback.json")
FALLBACK_MAX_KM = 5.0


def load_fallback(path: str | None = None) -> dict:
    # 檔案不存在或壞掉就當沒有備援（回空 dict），不讓備援本身變成新的當機點
    try:
        with open(path or FALLBACK_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _fallback_candidates(poi_type: str, lat: float, lon: float):
    # 回傳最近種子點的該類型候選 tuple（格式同 Overpass 候選）；沒有適用的種子就回 None
    seeds = load_fallback()
    best_key, best_d = None, None
    for key in seeds:
        try:
            k_lat, k_lon = (float(x) for x in key.split(","))
        except ValueError:
            continue
        d = haversine_m(lat, lon, k_lat, k_lon)
        if best_d is None or d < best_d:
            best_key, best_d = key, d
    if best_key is None or best_d > FALLBACK_MAX_KM * 1000:
        return None
    entries = seeds[best_key].get(poi_type) or []
    if not entries:
        return None
    return _Candidates(
        (
            {"tags": {"name": e["name"]}, "lat": e["lat"], "lon": e["lon"], "source": "fallback"}
            for e in entries
        ),
        "fallback",
        "fallback",
    )


def _candidates_with_fallback(poi_type, use_lat, use_lon, radius_meters, timeout, max_attempts):
    # 先走正常路徑；只有「現場查不到」（所有鏡像站失敗／斷路器開著／別的請求佔用）才改用種子
    # 2026-10-03修正（最終體檢 I-2）：不支援的類型先在 try 之前檢查。原本靠 `except ValueError: raise`
    # 區分「程式錯誤」與「網路錯誤」，但 requests 的 JSONDecodeError（鏡像站回 200＋HTML，例如場地
    # Wi-Fi 的登入頁）也是 ValueError 的子類別，被一起放行就沒走備援。現在 ValueError 不再特殊處理，
    # JSON 解析失敗＝這個鏡像站失敗，跟逾時一樣走備援
    # 2026-10-05修正（Google Places）：順序改成 Google（有金鑰且斷路器關）→ Overpass → 內建清單。
    # 沒有金鑰時 _fetch_google 立刻丟 GooglePlacesUnavailable，行為跟以前完全一樣
    global _last_provider
    if poi_type not in _POI_QUERIES:
        raise ValueError(f"不支援的POI類型：{poi_type}")
    lat_r, lon_r = round(use_lat, 3), round(use_lon, 3)
    try:
        result = _fetch_google(poi_type, lat_r, lon_r, timeout)
    except google_places.GooglePlacesUnavailable:
        try:
            result = _fetch_candidates(poi_type, lat_r, lon_r, radius_meters, timeout, max_attempts)
        except Exception:
            seeded = _fallback_candidates(poi_type, use_lat, use_lon)
            if seeded is None:
                raise
            print(f"[poi] 用離線備援回答 {poi_type}（現場查詢不可用）")
            result = seeded
    _last_provider = getattr(result, "provider", "osm")
    return result


def _fetch_google(poi_type: str, lat_rounded: float, lon_rounded: float, timeout) -> "_Candidates":
    # 2026-10-05新增：Google 這一層。快取命中就用（即使斷路器開著，5 分鐘內的資料還是真的）；
    # 沒金鑰／類型 Google 不支援／斷路器開著／請求失敗 → 丟 GooglePlacesUnavailable，呼叫端改走 OSM
    if poi_type not in google_places.GOOGLE_TYPES:
        raise google_places.GooglePlacesUnavailable(f"Google 不支援的類型：{poi_type}")
    key = _cache_key("google", poi_type, lat_rounded, lon_rounded)
    hit = _poi_cache.get(key)
    if hit is not None:
        return _Candidates(hit, "cache", "google")
    if not google_places.is_configured():
        raise google_places.GooglePlacesUnavailable("沒有 GOOGLE_PLACES_API_KEY")
    candidates = google_places.search_nearby(poi_type, lat_rounded, lon_rounded, timeout=timeout)
    # 有結果才留 30 分鐘；空結果沿用預設（300 秒），免得 Google 一時查不到就 30 分鐘都不再問
    _poi_cache.put(key, tuple(candidates), ttl=GOOGLE_CACHE_TTL_SECONDS if candidates else None)
    return _Candidates(candidates, "live", "google")


def _nearest(candidates: tuple, lat: float, lon: float, need_coords: bool = False):
    # 從候選點挑離駕駛最近的；沒座標的候選排最後（字串版仍可用它的 tags）
    with_coords = [c for c in candidates if c.get("lat") is not None and c.get("lon") is not None]
    if with_coords:
        return min(with_coords, key=lambda c: haversine_m(lat, lon, float(c["lat"]), float(c["lon"])))
    if need_coords or not candidates:
        return None
    return candidates[0]


def find_nearest_poi(
    poi_type: str,
    lat: float | None = None,
    lon: float | None = None,
    radius_meters: int = 2000,
    timeout: int = 5,
    max_attempts: int = 3,
) -> str:
    # 2026-09-29新增：lat/lon是呼叫方（app.py）從請求裡拿到的真實使用者
    # 位置（例如瀏覽器定位）；沒有傳的話（None）才退回寫死的雲科大座標，
    # 這樣demo/測試環境沒有真實定位時還是能正常運作，不會直接壞掉
    # 2026-10-03修正：改用統一快取；座標先四捨五入到小數點後3位（約111公尺）當 key，理由同前——
    # 駕駛座標持續微幅變動，用完整精度永遠不會命中
    use_lat = lat if lat is not None else LATITUDE
    use_lon = lon if lon is not None else LONGITUDE
    candidates = _candidates_with_fallback(poi_type, use_lat, use_lon, radius_meters, timeout, max_attempts)
    label = _POI_QUERIES[poi_type][1]
    nearest = _nearest(candidates, use_lat, use_lon)
    if nearest is None:
        return f"附近查不到{label}資訊"
    # 2026-10-03修正（修正輪 2）：沒名字的廁所不要唸「最近的廁所是附近公廁」（重複），改唸「最近的公廁距離約N公尺」
    unnamed_toilet = poi_type == "toilets" and nearest["tags"].get("name") in (None, "", "附近公廁", "附近的廁所")
    text = _PoiText("最近的公廁" if unnamed_toilet else f"最近的{label}是{_describe_poi(nearest['tags'], label)}")
    # 2026-10-03修正（修正輪 I3b／S6）：句尾補「，距離約 N 公尺」——沒有距離，AI 常回「最近的廁所就在附近」這種廢話；
    # AI 答不出來時 app 也直接唸這句，有距離才有用
    if nearest.get("lat") is not None and nearest.get("lon") is not None:
        meters = int(round(haversine_m(use_lat, use_lon, float(nearest["lat"]), float(nearest["lon"]))))
        text = _PoiText(f"{text}距離約{meters}公尺" if unnamed_toilet else f"{text}，距離約{meters}公尺")
    # 2026-10-05新增（Google Places）：Google 明確說「現在沒開」才補一句；不知道（None）就不講，免得誤導
    if nearest.get("open_now") is False:
        text = _PoiText(f"{text}，目前未營業")
    text.origin = getattr(candidates, "origin", "live")
    text.provider = getattr(candidates, "provider", "osm")
    return text


# 2026-09-29新增：開放問答（延伸模式）要知道駕駛問的是哪一種POI，才能決定
# 要不要真的去查Overpass、查哪一種。這裡用最簡單的關鍵字比對，不是真正的
# NLU（自然語言理解），但駕駛問路況/地點通常用詞很直接（「加油站」「休息站」
# 這些詞本身就會出現在問句裡），簡單比對已經夠用，不用為了這個額外導入
# NLU或再多打一次AI去分類
_POI_KEYWORDS: dict[str, tuple[str, ...]] = {
    "fuel": ("加油站", "加油"),
    "rest_area": ("休息站", "服務區", "休息區"),
    # 2026-10-02新增（計畫 2 審查）：駕駛最常問的就是廁所。放在 convenience 之前，
    # 因為字典依插入順序比對、先中先贏，避免「超商的廁所」這類句子被別的類型搶走
    "toilets": ("廁所", "洗手間", "化妝室", "尿尿", "上個廁所"),
    "convenience": ("超商", "便利商店", "小七", "全家", "萊爾富", "ok超商", "OK超商"),
    "restaurant": ("餐廳", "吃飯", "吃東西", "用餐"),
    "fast_food": ("早餐店", "早餐", "速食店", "速食"),
    "cafe": ("咖啡廳", "咖啡店", "咖啡"),
    "clothes": ("衣服店", "服飾店", "買衣服", "服裝店"),
    "pharmacy": ("藥局", "藥妝店", "藥房"),
    "supermarket": ("超市", "量販店"),
    "bakery": ("麵包店", "麵包"),
    "parking": ("停車場", "停車"),
    "hospital": ("醫院", "急診"),
    "bank": ("銀行",),
    "atm": ("提款機", "ATM", "atm"),
}


def detect_poi_query(reply_text: str) -> str | None:
    # 依序檢查，只要有一種類型的關鍵字出現就回傳那個類型；一句話同時提到
    # 兩種類型的情況很少見，先不處理「同時查兩種」，回傳第一個比對到的就好
    for poi_type, keywords in _POI_KEYWORDS.items():
        if any(keyword in reply_text for keyword in keywords):
            return poi_type
    return None


def find_nearest_convenience_store(
    lat: float | None = None,
    lon: float | None = None,
    radius_meters: int = 2000,
    timeout: int = 5,
    max_attempts: int = 3,
) -> str:
    # 2026-09-29改：保留這個函式名稱跟簽名不變（/respond的need_rest流程、
    # 現有測試都在用，只多加了可選的lat/lon），內部改成呼叫通用版
    # find_nearest_poi("convenience")，行為完全一樣，只是實作改成共用
    # 同一套邏輯，不用維護兩份重複程式碼
    return find_nearest_poi(
        "convenience", lat=lat, lon=lon, radius_meters=radius_meters, timeout=timeout, max_attempts=max_attempts
    )




def find_nearest_poi_record(
    poi_type: str,
    lat: float | None = None,
    lon: float | None = None,
    radius_meters: int = 2000,
    timeout: int = 5,
    max_attempts: int = 3,
) -> dict | None:
    # 回傳 {"name","lat","lon","distance_m","poi_type","label"}；附近沒有符合的點回 None。
    # 網路失敗／斷路器開著會丟例外，由呼叫端（app.py）接住並退回既有行為。
    # 跟字串版共用同一份快取與「最近」的算法，所以兩邊一定是同一家（駕駛實測 D-4）
    use_lat = lat if lat is not None else LATITUDE
    use_lon = lon if lon is not None else LONGITUDE
    candidates = _candidates_with_fallback(poi_type, use_lat, use_lon, radius_meters, timeout, max_attempts)
    nearest = _nearest(candidates, use_lat, use_lon, need_coords=True)
    if nearest is None:
        return None
    label = _POI_QUERIES[poi_type][1]
    tags = nearest["tags"]
    name = tags.get("name") or f"附近的{label}"
    if tags.get("branch"):
        name += f"（{tags['branch']}）"
    p_lat, p_lon = float(nearest["lat"]), float(nearest["lon"])
    return {
        "source": nearest.get("source", "overpass"),  # 2026-10-03新增（POI 備援）："fallback"＝離線種子
        # 2026-10-03新增（最終體檢 M5）：這筆資料的來歷 "live"（剛現場查）／"cache"（統一快取）／"fallback"（離線種子），給決策 log 用
        "origin": getattr(candidates, "origin", "live"),
        # 2026-10-05新增（Google Places）：哪家地圖的資料 "google"／"osm"／"fallback"（快取命中也照實標）
        "provider": getattr(candidates, "provider", "osm"),
        "open_now": nearest.get("open_now"),
        "name": name,
        "lat": p_lat,
        "lon": p_lon,
        "distance_m": int(round(haversine_m(use_lat, use_lon, p_lat, p_lon))),
        "poi_type": poi_type,
        "label": label,
    }
