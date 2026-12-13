"""体験入店の日給確認専用アプリ。

地域を選ぶと、その地域のソープ求人一覧の全店舗について
体験入店の日給を各店舗ページから抽出し、高い順に表示する。
URLは画面に出さない。
"""

from __future__ import annotations

import csv
import io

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

MAX_RUNS_PER_SESSION = 10


def yen(value: int) -> str:
    return f"{value:,}円"


def render_listing(shops: list[dict], total: int | None = None) -> None:
    st.subheader("店舗一覧（体験入店の日給）")
    count = f"全{total}件中{len(shops)}件" if total else f"{len(shops)}件"
    found = sum(1 for s in shops if s["trial_daily_pay"])
    missing = sum(1 for s in shops if not s["trial_daily_pay"] and not s["error"])
    failed = sum(1 for s in shops if s["error"])
    st.caption(
        f"掲載店舗{count}について、各店舗ページから体験入店の日給を抽出し、"
        f"高い順に並べました（金額あり{found}件／未記載{missing}件／"
        f"取得失敗{failed}件）。未記載の店舗は推測で埋めていません。"
    )

    def short_name(name: str) -> str:
        return name[:18] + "..." if len(name) > 18 else name

    rows = []
    for shop in shops:
        if shop["error"]:
            pay = "取得失敗"
        elif shop["trial_daily_pay"]:
            pay = yen(shop["trial_daily_pay"])
        else:
            pay = "未記載"
        rows.append({
            "店名": short_name(shop["name"]),
            "体験入店の日給": pay,
            "店舗ページ": shop["url"],
        })
    st.dataframe(
        rows,
        hide_index=True,
        use_container_width=True,
        # 全行が入る高さにして、テーブル内のスクロールを無くす
        height=38 + 35 * len(rows),
        column_config={
            "店舗ページ": st.column_config.LinkColumn(
                "店舗ページ", display_text="開く"
            ),
        },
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
    st.title("体験入店の日給確認")
    st.caption(
        "地域を選んで「確認する」を押すと、その地域のソープ求人の全店舗について、"
        "体験入店の日給を高い順に表示します。"
    )

    region = st.selectbox("地域", list(REGIONS))
    if st.button("確認する", type="primary"):
        if st.session_state.get("run_count", 0) >= MAX_RUNS_PER_SESSION:
            st.warning("このセッションの確認上限に達しました。再読み込みしてください。")
        else:
            st.session_state["run_count"] = st.session_state.get("run_count", 0) + 1
            url = REGIONS[region]
            try:
                with st.spinner("一覧の全ページから店舗を集めています…"):
                    html = fetch_page_html(url)
                    shops, total = collect_listing_shops(
                        html, url, max_shops=200, max_pages=15
                    )
            except Exception as exc:
                st.error(f"一覧ページを取得できませんでした: {exc}")
            else:
                progress_bar = st.progress(0.0, text="各店舗ページを確認しています…")
                results = fetch_shop_trial_pays(
                    shops,
                    progress=lambda done, n: progress_bar.progress(
                        done / n, text=f"各店舗ページを確認しています… {done}/{n}件"
                    ),
                )
                progress_bar.empty()
                st.session_state["listing"] = {
                    "shops": sort_by_trial_pay(results),
                    "total": total,
                    "region": region,
                }

    if st.session_state.get("listing"):
        saved = st.session_state["listing"]
        render_listing(saved["shops"], saved["total"])


if __name__ == "__main__":
    main()
