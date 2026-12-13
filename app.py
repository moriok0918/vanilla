"""体験入店の日給確認専用アプリ。

地域を選ぶと、その地域のソープ求人一覧の全店舗について
体験入店の日給を各店舗ページから抽出し、高い順に表示する。
URLは画面に出さない。
"""

from __future__ import annotations

import csv
import html as html_lib
import io
import threading
import time
from datetime import datetime, timedelta, timezone

import streamlit as st

from core import (
    collect_listing_shops,
    fetch_page_html,
    fetch_shop_trial_pays,
    sort_by_trial_pay,
)

REGIONS = {
    "神奈川": "https://kanto.qzin.jp/kanagawa/biz_1/",
    "東京": "https://kanto.qzin.jp/tokyo/biz_1/",
    "千葉": "https://kanto.qzin.jp/chiba/biz_1/",
    "埼玉": "https://kanto.qzin.jp/saitama/biz_1/",
}

CACHE_TTL_SECONDS = 12 * 60 * 60  # 12時間
REFRESH_INTERVAL_SECONDS = 6 * 60 * 60  # バッチ更新は6時間ごと
JST = timezone(timedelta(hours=9))


def fetch_region_data(region: str) -> dict:
    """地域の全店舗の体験入店の日給を実際に取得する。"""
    url = REGIONS[region]
    html = fetch_page_html(url)
    shops, total = collect_listing_shops(html, url, max_shops=200, max_pages=15)
    results = fetch_shop_trial_pays(shops)
    now = datetime.now(JST)
    return {
        "shops": sort_by_trial_pay(results),
        "total": total,
        "region": region,
        "fetched_at": now.strftime("%Y-%m-%d %H:%M"),
        "fetched_ts": now.timestamp(),
    }


@st.cache_resource
def get_store() -> dict:
    """全訪問者で共有するキャッシュ置き場（サーバープロセス内）。"""
    return {"data": {}, "lock": threading.Lock(), "warmer_started": False}


def _warm_loop(store: dict) -> None:
    """全地域を事前取得し、6時間ごとに更新し続けるバッチスレッド。"""
    while True:
        for region in REGIONS:
            try:
                data = fetch_region_data(region)
            except Exception:
                continue  # 失敗した地域は次回に回す
            with store["lock"]:
                store["data"][region] = data
        time.sleep(REFRESH_INTERVAL_SECONDS)


def ensure_warmer() -> dict:
    store = get_store()
    with store["lock"]:
        if not store["warmer_started"]:
            store["warmer_started"] = True
            threading.Thread(
                target=_warm_loop, args=(store,), daemon=True
            ).start()
    return store


def load_region(region: str) -> dict:
    """キャッシュが新しければそれを返し、無ければ取得して保存する。"""
    store = ensure_warmer()
    with store["lock"]:
        cached = store["data"].get(region)
    if cached and time.time() - cached["fetched_ts"] < CACHE_TTL_SECONDS:
        return cached
    data = fetch_region_data(region)
    with store["lock"]:
        store["data"][region] = data
    return data


def yen(value: int) -> str:
    return f"{value:,}円"


def render_listing(
    shops: list[dict], total: int | None = None, fetched_at: str = ""
) -> None:
    st.subheader("店舗一覧（体験入店の日給）")
    count = f"全{total}件中{len(shops)}件" if total else f"{len(shops)}件"
    found = sum(1 for s in shops if s["trial_daily_pay"])
    missing = sum(1 for s in shops if not s["trial_daily_pay"] and not s["error"])
    failed = sum(1 for s in shops if s["error"])
    fetched = f"取得日時: {fetched_at}（12時間キャッシュ）" if fetched_at else ""
    st.caption(
        f"掲載店舗{count}について、各店舗ページから体験入店の日給を抽出し、"
        f"高い順に並べました（金額あり{found}件／未記載{missing}件／"
        f"取得失敗{failed}件）。未記載の店舗は推測で埋めていません。{fetched}"
    )

    def short_name(name: str) -> str:
        return name[:18] + "..." if len(name) > 18 else name

    # 「開く」のセル全体をクリックできるよう、HTMLテーブルで表示する
    cell = "padding:6px 10px;border-bottom:1px solid rgba(128,128,128,.3)"
    body_rows = []
    for shop in shops:
        if shop["error"]:
            pay = "取得失敗"
        elif shop["trial_daily_pay"]:
            pay = yen(shop["trial_daily_pay"])
        else:
            pay = "未記載"
        name = html_lib.escape(short_name(shop["name"]))
        url = html_lib.escape(shop["url"], quote=True)
        body_rows.append(
            f'<tr><td style="{cell}">{name}</td>'
            f'<td style="{cell};text-align:right">{pay}</td>'
            f'<td style="padding:0;border-bottom:1px solid rgba(128,128,128,.3)">'
            f'<a href="{url}" target="_blank" rel="noopener" '
            f'style="display:block;padding:6px 10px;text-align:center">開く</a>'
            f"</td></tr>"
        )
    st.markdown(
        '<table style="width:100%;border-collapse:collapse">'
        f'<tr><th style="{cell};text-align:left">店名</th>'
        f'<th style="{cell};text-align:right">体験入店の日給</th>'
        f'<th style="{cell}">店舗ページ</th></tr>'
        + "".join(body_rows)
        + "</table>",
        unsafe_allow_html=True,
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["店名", "体験入店の日給", "根拠の記載", "店舗ページURL"])
    for shop in shops:
        writer.writerow([
            shop["name"],
            shop["trial_daily_pay"] or ("取得失敗" if shop["error"] else "未記載"),
            shop.get("evidence", ""),
            shop["url"],
        ])
    st.download_button(
        "CSVをダウンロード（検証用）",
        data=buffer.getvalue().encode("utf-8-sig"),
        file_name="trial_pay_listing.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="体験入店の日給確認", page_icon="🧮")
    ensure_warmer()  # 全地域の事前取得バッチを開始（初回のみ）
    st.title("体験入店の日給確認")
    st.caption(
        "地域を選んで「確認する」を押すと、その地域のソープ求人の全店舗について、"
        "体験入店の日給を高い順に表示します。"
    )

    region = st.selectbox("地域", list(REGIONS))
    if st.button("確認する", type="primary"):
        try:
            with st.spinner(
                "各店舗ページを確認しています…"
                "（キャッシュがあればすぐ表示されます）"
            ):
                st.session_state["listing"] = load_region(region)
        except Exception as exc:
            st.error(f"取得できませんでした: {exc}")

    if st.session_state.get("listing"):
        saved = st.session_state["listing"]
        render_listing(saved["shops"], saved["total"], saved["fetched_at"])


if __name__ == "__main__":
    main()
