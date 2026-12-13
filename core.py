"""Core logic for the soapland job-posting daily-pay simulator.

Design rules (from the SLC design):
- Never invent a value that the posting does not state. Missing fields stay
  None and are shown as 未記載, with a question to ask the shop.
- Money math is deterministic Python, never the LLM.
- Trial-entry / dekasegi / regular guarantees are separate modes and are
  never mixed into one number.
- The LLM (Groq) only extracts conditions and answers questions grounded in
  the extracted JSON + the sliced posting text.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_PAGE_BYTES = 2_000_000
MAX_SLICE_CHARS = 6_000

KEYWORDS = (
    "バック", "保証", "雑費", "日給", "接客", "勤務", "コース", "指名",
    "寮", "交通費", "検査", "体入", "体験入店", "出稼ぎ", "給与", "手取り",
    "送迎", "罰金", "ノルマ", "撮影", "衣装", "入店祝い", "ボーナス",
)


# --------------------------------------------------------------------------
# Fetching (with basic SSRF guard)
# --------------------------------------------------------------------------

class FetchError(Exception):
    pass


def _assert_public_host(hostname: str) -> None:
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise FetchError(f"ホスト名を解決できません: {hostname}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_reserved or ip.is_multicast or ip.is_unspecified
        ):
            raise FetchError("プライベートIPへのアクセスは禁止されています")


def fetch_page_html(url: str) -> str:
    """Fetch a posting page and return its HTML. Raises FetchError."""
    session = requests.Session()
    current = url.strip()
    for _ in range(5):  # manual redirects, validating each hop
        parsed = urlparse(current)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise FetchError("http/https のURLを入力してください")
        _assert_public_host(parsed.hostname)
        try:
            resp = session.get(
                current,
                timeout=15,
                allow_redirects=False,
                headers={"User-Agent": "Mozilla/5.0 (compatible; VanillaSimulator/0.1)"},
                stream=True,
            )
        except requests.RequestException as exc:
            raise FetchError(f"ページを取得できませんでした: {exc}") from exc
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location")
            if not location:
                raise FetchError("リダイレクト先がありません")
            current = requests.compat.urljoin(current, location)
            continue
        if resp.status_code != 200:
            raise FetchError(
                f"ページを取得できませんでした (HTTP {resp.status_code})。"
                "本文の貼り付け入力を使ってください"
            )
        content_type = resp.headers.get("Content-Type", "")
        if "html" not in content_type and "text" not in content_type:
            raise FetchError("HTMLページではないようです。本文の貼り付け入力を使ってください")
        raw = resp.raw.read(MAX_PAGE_BYTES + 1, decode_content=True)
        if len(raw) > MAX_PAGE_BYTES:
            raise FetchError("ページが大きすぎます。本文の貼り付け入力を使ってください")
        resp.encoding = resp.apparent_encoding or "utf-8"
        return raw.decode(resp.encoding, errors="replace")
    raise FetchError("リダイレクトが多すぎます")


def fetch_page_text(url: str) -> str:
    """Fetch a posting page and return visible text. Raises FetchError."""
    return html_to_text(fetch_page_html(url))


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "form", "iframe"]):
        tag.decompose()
    # 表の行はセル同士の対応（例: 給与例の「5時間で 70,000円」）を壊さないよう
    # 1行にまとめる。セルごとに改行すると、切り取り時に時間と金額が離れて
    # LLMが別の行の金額と結び付けてしまう。
    for tr in reversed(soup.find_all("tr")):
        cells = [
            cell.get_text(" ", strip=True)
            for cell in tr.find_all(["th", "td"], recursive=False)
        ]
        cells = [c for c in cells if c]
        if cells:
            tr.replace_with("\n" + " | ".join(cells) + "\n")
    lines = [line.strip() for line in soup.get_text("\n").splitlines()]
    return "\n".join(line for line in lines if line)


def slice_relevant_text(text: str, max_chars: int = MAX_SLICE_CHARS) -> str:
    """Keep only lines relevant to pay conditions (free-tier token budget)."""
    lines = text.splitlines()
    kept: list[str] = []
    seen: set[int] = set()
    for i, line in enumerate(lines):
        if any(k in line for k in KEYWORDS):
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(lines) and j not in seen:
                    seen.add(j)
                    kept.append(lines[j])
    sliced = "\n".join(kept)
    return sliced[:max_chars] if sliced else text[:max_chars]


# --------------------------------------------------------------------------
# Area listing pages (shop name + trial-entry daily pay per shop)
# --------------------------------------------------------------------------

_RESERVED_SLUG_PREFIXES = (
    "area_", "biz_", "special", "mypage", "search", "ranking", "group",
)


def parse_shop_links(
    html: str, base_url: str, limit: int = 20, strict: bool = True
) -> list[dict]:
    """エリア一覧ページから掲載店舗のリンクを取り出す。

    一覧ページ自体には体験入店の日給が載っていないため、各店舗ページを
    たどる必要がある。PICK UP広告やエリアPRは、こだわり一覧と給与表を
    持つ通常掲載の枠に入っていないことで除外する。
    strict=False は総件数に届かない場合の緩和パスで、給与表や
    「続きを読む」を持つ枠も掲載店舗として拾う。
    """
    soup = BeautifulSoup(html, "html.parser")
    base_host = urlparse(base_url).hostname
    shops: list[dict] = []
    seen_urls: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        url = urljoin(base_url, anchor["href"])
        parsed = urlparse(url)
        if parsed.hostname != base_host or url in seen_urls:
            continue
        segments = [s for s in parsed.path.split("/") if s]
        if len(segments) != 1:
            continue
        slug = segments[0]
        reserved = _RESERVED_SLUG_PREFIXES if strict else ("area_", "biz_")
        if slug.startswith(reserved) or "." in slug:
            continue
        # 通常掲載の枠（こだわり一覧＋給与表）の中のリンクだけを残す
        node = anchor
        in_listing = False
        for _ in range(7):
            node = node.parent
            if node is None:
                break
            # 他店舗のリンクまで含む祖先は一覧全体なので、それ以上登らない
            slugs = {
                s[0]
                for link in node.find_all("a", href=True)
                if len(s := [p for p in urlparse(
                    urljoin(base_url, link["href"])).path.split("/") if p]) == 1
            }
            if len(slugs) > 1:
                break
            text = node.get_text(" ", strip=True)
            if strict:
                matched = "こだわり一覧" in text and "給与" in text
            else:
                matched = any(
                    k in text for k in ("こだわり一覧", "給与", "勤務地", "続きを読む")
                )
            if matched:
                in_listing = True
                break
        if not in_listing:
            continue
        name = anchor.get_text(" ", strip=True)
        if not name or name in ("続きを読む", "詳細を見る", "詳細"):
            img = anchor.find("img")
            alt = (img.get("alt") or "").strip() if img else ""
            name = alt or ("" if name in ("続きを読む", "詳細を見る", "詳細") else name)
        seen_urls.add(url)
        shops.append({"name": name or slug, "url": url})
        if len(shops) >= limit:
            break
    return shops


def extract_trial_pay_with_evidence(text: str) -> tuple[int | None, str]:
    """体験入店の日給と、その根拠となった記載を取り出す。

    無ければ (None, "")。推測で埋めない。
    """
    flat = re.sub(r"\s+", " ", text)
    for pattern in (
        r"体入給与[^0-9]{0,10}日給\s*([\d,]+)\s*円",
        r"体験入店保証額[^0-9]{0,8}([\d,]+)\s*円",
        r"体入保証[^0-9]{0,8}([\d,]+)\s*円",
    ):
        m = re.search(pattern, flat)
        if m:
            return _yen(m.group(1)), m.group(0)
    for pattern in (
        r"体験入店保証額[^0-9]{0,8}([\d.]+)\s*万円",
        r"体入保証[^0-9]{0,8}([\d.]+)\s*万円",
    ):
        m = re.search(pattern, flat)
        if m:
            return int(float(m.group(1)) * 10_000), m.group(0)
    return None, ""


def extract_trial_pay(text: str) -> int | None:
    return extract_trial_pay_with_evidence(text)[0]


def parse_listing_total(html: str) -> int | None:
    """一覧ページの「71件中1～20件目」から総件数を取り出す。"""
    m = re.search(r"(\d+)\s*件中", html_to_text(html))
    return int(m.group(1)) if m else None


def parse_pagination_urls(html: str, base_url: str) -> list[str]:
    """一覧ページ内のページネーションリンク（数字・次へ・page=）を取り出す。"""
    soup = BeautifulSoup(html, "html.parser")
    base = urlparse(base_url)
    urls: list[str] = []
    for anchor in soup.find_all("a", href=True):
        url = urljoin(base_url, anchor["href"])
        parsed = urlparse(url)
        if parsed.hostname != base.hostname or url == base_url:
            continue
        label = anchor.get_text(" ", strip=True)
        is_page_link = (
            label.isdigit()
            or label in ("次へ", "›", "»", ">")
            or "page" in parsed.query
            or "page" in parsed.path
        )
        if not is_page_link:
            continue
        if not (parsed.path.startswith(base.path) or "page" in parsed.query):
            continue
        if url not in urls:
            urls.append(url)
    return urls


def collect_listing_shops(
    first_html: str,
    base_url: str,
    fetch_html=fetch_page_html,
    max_shops: int = 100,
    max_pages: int = 10,
) -> tuple[list[dict], int | None]:
    """一覧の全ページをたどって掲載店舗を集める（総件数まで、最大100件）。"""
    total = parse_listing_total(first_html)
    target = min(total or max_shops, max_shops)
    shops: list[dict] = []
    seen: set[str] = set()
    fetched_pages: list[tuple[str, str]] = [(first_html, base_url)]

    def add(page_html: str, page_url: str, strict: bool = True) -> int:
        added = 0
        for shop in parse_shop_links(
            page_html, page_url, limit=max_shops, strict=strict
        ):
            if shop["url"] not in seen and len(shops) < target:
                seen.add(shop["url"])
                shops.append(shop)
                added += 1
        return added

    add(first_html, base_url)
    visited = {base_url}
    queue = parse_pagination_urls(first_html, base_url)
    pages = 1
    while queue and len(shops) < target and pages < max_pages:
        page_url = queue.pop(0)
        if page_url in visited:
            continue
        visited.add(page_url)
        try:
            page_html = fetch_html(page_url)
        except Exception:
            continue
        pages += 1
        fetched_pages.append((page_html, page_url))
        add(page_html, page_url)
        for next_url in parse_pagination_urls(page_html, page_url):
            if next_url not in visited and next_url not in queue:
                queue.append(next_url)

    # ページネーションリンクが取れない場合は、よくあるURL形式を試す。
    # 新しい店舗が増えた形式だけを採用し、増えなければ打ち切る。
    if len(shops) < target:
        sep = "&" if "?" in base_url else "?"
        templates = [
            lambda n: f"{base_url}{sep}page={n}",
            lambda n: f"{base_url.rstrip('/')}/page_{n}/",
            lambda n: f"{base_url}{sep}p={n}",
        ]
        working = None
        for n in range(2, max_pages + 1):
            if len(shops) >= target:
                break
            candidates = [working] if working else templates
            progressed = False
            for template in candidates:
                page_url = template(n)
                if page_url in visited:
                    continue
                visited.add(page_url)
                try:
                    page_html = fetch_html(page_url)
                except Exception:
                    continue
                fetched_pages.append((page_html, page_url))
                if add(page_html, page_url):
                    working = template
                    progressed = True
                    break
            if not progressed:
                break

    # 総件数に届かない場合は、通常掲載の枠の条件を緩めて拾い直す
    # （こだわり一覧が無い掲載枠などを取りこぼしている可能性がある）
    if len(shops) < target:
        for page_html, page_url in fetched_pages:
            if len(shops) >= target:
                break
            add(page_html, page_url, strict=False)
    return shops, total


def fetch_shop_trial_pays(
    shops: list[dict], fetch=fetch_page_text, progress=None, workers: int = 5
) -> list[dict]:
    """各店舗ページを取得し、店名と体験入店の日給を集める（並行取得）。"""
    def one(shop: dict) -> dict:
        entry = {"name": shop["name"], "url": shop["url"],
                 "trial_daily_pay": None, "evidence": "", "error": ""}
        try:
            text = fetch(shop["url"])
        except Exception as exc:
            entry["error"] = str(exc)
        else:
            entry["name"] = extract_shop_name(text) or shop["name"]
            pay, evidence = extract_trial_pay_with_evidence(text)
            entry["trial_daily_pay"] = pay
            entry["evidence"] = evidence
        return entry

    results: list[dict] = [None] * len(shops)  # type: ignore[list-item]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, shop): i for i, shop in enumerate(shops)}
        done = 0
        for future in as_completed(futures):
            results[futures[future]] = future.result()
            done += 1
            if progress:
                progress(done, len(shops))
    return results


def sort_by_trial_pay(shops: list[dict]) -> list[dict]:
    """体験入店の日給が高い順。未記載はその次、取得失敗は最後。"""
    def key(shop: dict):
        pay = shop.get("trial_daily_pay")
        if pay:
            return (0, -pay)
        return (2, 0) if shop.get("error") else (1, 0)

    return sorted(shops, key=key)


# --------------------------------------------------------------------------
# Extraction schema
# --------------------------------------------------------------------------

@dataclass
class CourseBack:
    minutes: int
    back_min: int | None = None
    back_max: int | None = None
    evidence: str = ""


@dataclass
class Conditions:
    shop_name: str = ""
    courses: list[CourseBack] = field(default_factory=list)
    clients_per_day_min: int | None = None
    clients_per_day_max: int | None = None
    avg_minutes: int | None = None
    trial_daily_pay: int | None = None          # 体験入店
    dekasegi_guarantee: int | None = None       # 出稼ぎ保証
    dekasegi_hours: int | None = None
    regular_guarantee: int | None = None        # 通常在籍の保証額
    daily_deduction: int | None = None          # 雑費など1日に引かれる金額
    work_hours_text: str = ""
    contradictions: list[str] = field(default_factory=list)
    missing_questions: list[str] = field(default_factory=list)
    source: str = "regex"  # or "groq"

    def to_dict(self) -> dict[str, Any]:
        return {
            "shop_name": self.shop_name,
            "courses": [vars(c) for c in self.courses],
            "clients_per_day": [self.clients_per_day_min, self.clients_per_day_max],
            "avg_minutes": self.avg_minutes,
            "trial_daily_pay": self.trial_daily_pay,
            "dekasegi_guarantee": self.dekasegi_guarantee,
            "dekasegi_hours": self.dekasegi_hours,
            "regular_guarantee": self.regular_guarantee,
            "daily_deduction": self.daily_deduction,
            "work_hours_text": self.work_hours_text,
            "contradictions": self.contradictions,
            "missing_questions": self.missing_questions,
        }


def _yen(s: str) -> int:
    return int(s.replace(",", "").replace("，", ""))


def extract_shop_name(text: str) -> str:
    """店名を決定的に取り出す。店舗情報の「店名」行を優先し、
    無ければページタイトル（先頭行）の店名部分を使う。取れなければ空文字。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        m = re.match(r"店\s*名\s*[|：:]\s*(.+)", line)
        if m:
            candidate = m.group(1).split("|")[0].strip()
        elif re.fullmatch(r"店\s*名", line) and i + 1 < len(lines):
            candidate = lines[i + 1].split("|")[0].strip()
        else:
            continue
        if candidate and len(candidate) <= 40:
            return candidate
    for line in lines[:5]:
        if "求人" not in line:
            continue
        name = re.split(r"[（(［\[]", line)[0]
        name = re.split(r"[｜|]", name)[0].strip(" 【】")
        if name and len(name) <= 40 and "求人" not in name:
            return name
    return ""


def normalize_work_hours(text: str) -> list[str]:
    """勤務時間の表記リストを整理する。

    給与例（金額を含むもの）を除き、「12時間ぐらいです！」「1日12時間～」
    「12時間くらい」のような同内容の言い換えを1件にまとめる。
    """
    result: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[;；\n]", text):
        cleaned = part.strip().rstrip("！!♪。")
        cleaned = re.sub(r"です$", "", cleaned).strip()
        if not cleaned or "円" in cleaned:
            continue
        m = re.fullmatch(
            r"(?:1日)?\s*(約)?(\d+(?:\.\d+)?)時間(ぐらい|くらい|程度|～|~|以上|以内)?",
            cleaned,
        )
        if m:
            hours = m.group(2)
            key = f"duration:{hours}"
            if key in seen:
                continue
            seen.add(key)
            vague = bool(m.group(1)) or m.group(3) in ("ぐらい", "くらい", "程度")
            suffix = "以上" if m.group(3) in ("～", "~", "以上") and not vague else ""
            result.append(f"1日{'約' if vague else ''}{hours}時間{suffix}")
            continue
        key = re.sub(r"[\s　]|ぐらい|くらい|約", "", cleaned)
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def extract_with_regex(text: str) -> Conditions:
    """Deterministic fallback extraction. Only states what the text states."""
    cond = Conditions(source="regex")
    cond.shop_name = extract_shop_name(text)
    flat = re.sub(r"\s+", " ", text).replace("〜", "～")

    # Course backs: "60分12,000円～17,200円" / "60分バック 最大20,000～25,000円"
    seen_minutes: set[int] = set()
    for m in re.finditer(
        r"(\d{2,3})\s*分[^。\n]{0,12}?([\d,]{4,})\s*円?\s*[～~\-−]\s*([\d,]{4,})\s*円",
        flat,
    ):
        minutes = int(m.group(1))
        if minutes in seen_minutes or not (30 <= minutes <= 300):
            continue
        seen_minutes.add(minutes)
        cond.courses.append(CourseBack(
            minutes=minutes,
            back_min=_yen(m.group(2)),
            back_max=_yen(m.group(3)),
            evidence=m.group(0)[:80],
        ))
    # コース別バック表: "130 分 | 46,000 円 | 26,000 円 （56％）"
    # （接客時間 | 客の料金 | バック額 の3列。2列の料金表とは区別する）
    for m in re.finditer(
        r"(\d{2,3})\s*分\s*\|\s*[\d,]+\s*円\s*\|\s*([\d,]+)\s*円",
        flat,
    ):
        minutes = int(m.group(1))
        if minutes in seen_minutes or not (30 <= minutes <= 300):
            continue
        seen_minutes.add(minutes)
        cond.courses.append(CourseBack(
            minutes=minutes,
            back_min=_yen(m.group(2)),
            back_max=_yen(m.group(2)),
            evidence=m.group(0)[:80],
        ))
    cond.courses.sort(key=lambda c: c.minutes)

    m = re.search(r"接客数[^0-9]{0,6}(\d+)\s*[～~\-−]\s*(\d+)\s*人", flat)
    if m:
        cond.clients_per_day_min = int(m.group(1))
        cond.clients_per_day_max = int(m.group(2))

    m = re.search(r"平均接客時間[^0-9]{0,6}(\d+)\s*分", flat)
    if m:
        cond.avg_minutes = int(m.group(1))

    cond.trial_daily_pay = extract_trial_pay(text)

    m = re.search(r"1日\s*(\d+)\s*時間勤務で\s*[『「]?\s*([\d,]+)\s*円[』」]?\s*保証", flat)
    if m:
        cond.dekasegi_hours = int(m.group(1))
        cond.dekasegi_guarantee = _yen(m.group(2))

    # 店舗情報の「勤務時間」行を公式表記として優先する
    for line in text.splitlines():
        m = re.match(r"\s*勤務時間\s*[|：:]\s*(.+)", line)
        if m:
            cond.work_hours_text = ";".join(normalize_work_hours(m.group(1)))
            break
    if not cond.work_hours_text:
        m = re.search(
            r"勤務時間[^。\n]{0,30}?(\d{1,2}:\d{2}\s*[～~\-−]\s*\d{1,2}:\d{2})", flat
        )
        if m:
            cond.work_hours_text = m.group(1)

    _fill_missing_questions(cond)
    _check_contradictions(cond)
    return cond


def fill_missing_from_regex(cond: Conditions, text: str) -> Conditions:
    """LLM抽出で欠けた項目を、決定的な正規表現抽出で補う。

    平均接客時間のような定型表記はLLMが落とすことがあるため、
    書かれているのに null になっている項目だけを補完する。
    勤務時間は店舗情報の公式表記が取れればそちらを優先する。
    """
    fallback = extract_with_regex(text)
    if not cond.shop_name:
        cond.shop_name = fallback.shop_name
    known_minutes = {c.minutes for c in cond.courses}
    for course in fallback.courses:
        if course.minutes not in known_minutes:
            cond.courses.append(course)
    cond.courses.sort(key=lambda c: c.minutes)
    for attr in (
        "clients_per_day_min", "clients_per_day_max", "avg_minutes",
        "trial_daily_pay", "dekasegi_guarantee", "dekasegi_hours",
    ):
        if getattr(cond, attr) is None:
            setattr(cond, attr, getattr(fallback, attr))
    if fallback.work_hours_text:
        cond.work_hours_text = fallback.work_hours_text
    elif cond.work_hours_text:
        cond.work_hours_text = ";".join(normalize_work_hours(cond.work_hours_text))
    return cond


def _fill_missing_questions(cond: Conditions) -> None:
    q = cond.missing_questions
    if not cond.courses:
        q.append("コースごとのバック額（率か固定額か）はいくらですか")
    elif any(c.back_min != c.back_max for c in cond.courses):
        q.append("バックがレンジの下限になる場合と上限になる場合の条件は何ですか")
    if cond.regular_guarantee is None:
        q.append("通常在籍時の保証額・適用期間・適用条件は何ですか")
    if cond.daily_deduction is None:
        q.append("雑費など1日に引かれる金額の内訳と合計はいくらですか")
    q.append("割引やイベント時にバックはどう変わりますか")
    q.append("指名料の本人取り分はいくらですか")


def _check_contradictions(cond: Conditions) -> None:
    # コース時間が長いのにバックが下がるのは、求人の矛盾か抽出誤りのどちらか。
    ordered = sorted(cond.courses, key=lambda c: c.minutes)
    for shorter, longer in zip(ordered, ordered[1:]):
        shorter_low = shorter.back_min or shorter.back_max
        longer_high = longer.back_max or longer.back_min
        if shorter_low and longer_high and longer_high < shorter_low:
            cond.contradictions.append(
                f"{longer.minutes}分コースのバック（{longer_high:,}円）が"
                f"{shorter.minutes}分コース（{shorter_low:,}円）より低く、"
                "求人記載の矛盾か抽出誤りの可能性があります"
            )
    if cond.courses and cond.clients_per_day_max and cond.avg_minutes:
        needed = cond.clients_per_day_max * cond.avg_minutes
        if needed >= 12 * 60:
            cond.contradictions.append(
                f"接客数上限{cond.clients_per_day_max}人×平均{cond.avg_minutes}分"
                f"＝接客だけで{needed // 60}時間になり、休憩・片付けを入れると"
                "現実の拘束時間を超えます"
            )


# --------------------------------------------------------------------------
# Groq extraction + Q&A
# --------------------------------------------------------------------------

EXTRACTION_PROMPT = """あなたは風俗求人ページから給与条件を抽出する係です。
以下の求人テキストに書かれていることだけを抽出し、JSONで返してください。
書かれていない項目は null にし、推測で埋めないでください。
宣伝用のモデルケース（日給○万円可能など）は条件と混ぜないでください。
体験入店・出稼ぎ・通常在籍の保証は分けてください。
courses は「1回の接客コース時間（分）」に対する「1本あたりの本人バック額」だけです。
勤務時間（○時間勤務）、日給、給与例、初日の給与、月収、保証額を courses に入れないでください。
「○時間」という勤務時間を分に換算してコース時間にしないでください。
「○分」とバック額が同じ記載に明記されている場合だけ courses に入れ、
evidence にはその記載をそのまま引用してください。
コース別バックの記載がなければ courses は空配列にしてください。
work_hours_text には店舗情報の勤務時間・シフト条件だけを入れてください。
女の子の勤務実績例、給与例、初日の勤務時間は入れないでください。
重複する表記は除き、セミコロン区切りにしてください。
数字同士が矛盾する場合は contradictions に日本語で書いてください。

JSON形式:
{
  "courses": [{"minutes": 60, "back_min": 12000, "back_max": 17200, "evidence": "根拠の短い引用"}],
  "clients_per_day_min": null, "clients_per_day_max": null,
  "avg_minutes": null,
  "trial_daily_pay": null,
  "dekasegi_guarantee": null, "dekasegi_hours": null,
  "regular_guarantee": null,
  "daily_deduction": null,
  "work_hours_text": "",
  "contradictions": [],
  "missing_questions": ["店に確認すべき質問"]
}

求人テキスト:
---
{text}
---"""

QA_SYSTEM_PROMPT = """あなたは求人ページの内容に基づいて質問に答える係です。
ルール:
- 根拠は、渡された抽出済み条件JSONと求人テキストだけです。
- 書かれていないことは「未記載です」と答え、推測で埋めないでください。その場合は店への確認質問を1つ提示してください。
- 金額の計算は、抽出済み条件の数字を使って式を示してください。レンジがある場合は幅で答えてください。
- 体験入店・出稼ぎ・通常在籍の制度を混ぜないでください。
- 求人の宣伝文句を事実として断定しないでください。「求人には〜と書かれています」と区別してください。
- 簡潔に日本語で答えてください。"""


def _groq_chat(api_key: str, model: str, messages: list[dict], json_mode: bool = False) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    resp = requests.post(
        GROQ_ENDPOINT,
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=60,
    )
    if resp.status_code == 429:
        raise RuntimeError("Groq無料枠のレート制限に達しました。少し待って再試行してください")
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


_FULLWIDTH = str.maketrans("０１２３４５６７８９，", "0123456789,")


def _amount_forms(amount: int) -> list[str]:
    """求人テキスト中に現れうる金額の表記ゆれ。"""
    forms = [f"{amount:,}", str(amount)]
    if amount % 10_000 == 0:
        forms.append(f"{amount // 10_000}万円")
    elif amount % 1_000 == 0:
        forms.append(f"{amount / 10_000:g}万円")
    return forms


def _validate_courses(courses: list[CourseBack], sliced_text: str) -> list[CourseBack]:
    """LLMが返したコース別バックを、求人テキストの記載と照合して検証する。

    「○分」と金額が同じ記載（次の「○分」が現れるまでの範囲）に
    実際に書かれているものだけを残す。勤務時間（○時間）や日給・給与例の
    金額をコースバックに読み替えた抽出は、ここで落ちる。
    """
    flat = re.sub(r"\s+", "", sliced_text.translate(_FULLWIDTH))
    minute_positions = [m.start() for m in re.finditer(r"\d+分", flat)]
    kept: list[CourseBack] = []
    seen_minutes: set[int] = set()
    for course in courses:
        if not (30 <= course.minutes <= 300) or course.minutes in seen_minutes:
            continue
        amounts = [a for a in (course.back_min, course.back_max) if a]
        if not amounts or any(a <= 0 for a in amounts):
            continue
        if course.back_min and course.back_max and course.back_max < course.back_min:
            continue
        grounded = False
        for m in re.finditer(rf"(?<!\d){course.minutes}分", flat):
            start = max(0, m.start() - 30)
            later = [p for p in minute_positions if p > m.start()]
            end = min(later[0] if later else len(flat), m.end() + 70)
            segment = flat[start:end]
            if all(
                any(form in segment for form in _amount_forms(amount))
                for amount in amounts
            ):
                grounded = True
                break
        if grounded:
            seen_minutes.add(course.minutes)
            kept.append(course)
    kept.sort(key=lambda c: c.minutes)
    return kept


def extract_with_groq(api_key: str, model: str, sliced_text: str) -> Conditions:
    content = _groq_chat(
        api_key, model,
        # プロンプト内のJSONの波括弧を str.format が置換対象と誤認するため replace を使う
        [{"role": "user", "content": EXTRACTION_PROMPT.replace("{text}", sliced_text)}],
        json_mode=True,
    )
    data = json.loads(content)
    cond = Conditions(source="groq")
    for c in data.get("courses") or []:
        if c.get("minutes"):
            cond.courses.append(CourseBack(
                minutes=int(c["minutes"]),
                back_min=c.get("back_min"),
                back_max=c.get("back_max"),
                evidence=str(c.get("evidence", ""))[:80],
            ))
    # LLMの抽出をそのまま信じず、求人テキストの記載と照合してから使う
    cond.courses = _validate_courses(cond.courses, sliced_text)
    cond.clients_per_day_min = data.get("clients_per_day_min")
    cond.clients_per_day_max = data.get("clients_per_day_max")
    cond.avg_minutes = data.get("avg_minutes")
    cond.trial_daily_pay = data.get("trial_daily_pay")
    cond.dekasegi_guarantee = data.get("dekasegi_guarantee")
    cond.dekasegi_hours = data.get("dekasegi_hours")
    cond.regular_guarantee = data.get("regular_guarantee")
    cond.daily_deduction = data.get("daily_deduction")
    cond.work_hours_text = ";".join(
        normalize_work_hours(str(data.get("work_hours_text") or ""))
    )
    cond.contradictions = [str(x) for x in (data.get("contradictions") or [])]
    cond.missing_questions = [str(x) for x in (data.get("missing_questions") or [])]
    if not cond.missing_questions:
        _fill_missing_questions(cond)
    if not cond.courses and not any("コース" in q for q in cond.missing_questions):
        cond.missing_questions.insert(
            0, "コースごとのバック額（率か固定額か）はいくらですか"
        )
    _check_contradictions(cond)
    return cond


def answer_question(
    api_key: str, model: str, cond: Conditions, sliced_text: str,
    history: list[dict], question: str,
) -> str:
    context = (
        "抽出済み条件JSON:\n" + json.dumps(cond.to_dict(), ensure_ascii=False)
        + "\n\n求人テキスト（抜粋）:\n" + sliced_text
    )
    messages = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": context},
        {"role": "assistant", "content": "承知しました。この求人の記載に基づいて答えます。"},
        *history[-6:],
        {"role": "user", "content": question},
    ]
    return _groq_chat(api_key, model, messages)


# --------------------------------------------------------------------------
# Simulator (deterministic)
# --------------------------------------------------------------------------

def simulate(
    course: CourseBack,
    counts: list[int],
    daily_deduction: int,
    regular_guarantee: int | None,
) -> list[dict[str, Any]]:
    """Daily-pay range per client count. Deduction/guarantee are explicit inputs."""
    rows = []
    for n in counts:
        low = (course.back_min or 0) * n
        high = (course.back_max or course.back_min or 0) * n
        if regular_guarantee:
            low = max(low, regular_guarantee)
            high = max(high, regular_guarantee)
        rows.append({
            "count": n,
            "low": low - daily_deduction,
            "high": high - daily_deduction,
        })
    return rows
