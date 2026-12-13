"""ソープ求人 日給シミュレータ (Streamlit + Groq)

URLを入力すると求人条件を抽出し、
その求人内容に基づく質問応答を出力する。

APIキーは Streamlit Secrets の GROQ_API_KEY、または環境変数から読む。
コードやリポジトリには絶対に書かない。
"""

from __future__ import annotations

import csv
import io
import os

import streamlit as st

from core import (
    DEFAULT_MODEL,
    Conditions,
    FetchError,
    answer_question,
    collect_listing_shops,
    extract_with_groq,
    fill_missing_from_regex,
    extract_with_regex,
    fetch_page_html,
    fetch_shop_trial_pays,
    html_to_text,
    parse_shop_links,
    slice_relevant_text,
    sort_by_trial_pay,
)

MAX_EXTRACTIONS_PER_SESSION = 10
MAX_QUESTIONS_PER_SESSION = 30


def get_api_key() -> str | None:
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GROQ_API_KEY")


def get_model() -> str:
    try:
        return st.secrets.get("GROQ_MODEL") or DEFAULT_MODEL
    except Exception:
        return os.environ.get("GROQ_MODEL") or DEFAULT_MODEL


def yen(n: int | None) -> str:
    return "未記載" if n is None else f"{n:,}円"


def back_range(back_min: int | None, back_max: int | None) -> str:
    if back_min and back_max:
        if back_min == back_max:
            return f"{back_min:,}円"
        return f"{back_min:,}円〜{back_max:,}円"
    if back_min:
        return f"{back_min:,}円〜"
    if back_max:
        return f"〜{back_max:,}円"
    return "未記載"


def run_extraction(text: str) -> tuple[Conditions, str]:
    sliced = slice_relevant_text(text)
    api_key = get_api_key()
    cond: Conditions | None = None
    if api_key:
        try:
            cond = extract_with_groq(api_key, get_model(), sliced)
        except Exception as exc:  # fall back to deterministic extraction
            st.warning(f"Groq抽出に失敗したため簡易抽出に切り替えました: {exc}")
    if cond is None:
        cond = extract_with_regex(text)
    # LLMが落とした定型項目（店名・平均接客時間など）を全文から決定的に補う
    cond = fill_missing_from_regex(cond, text)
    return cond, sliced


def render_conditions(cond: Conditions) -> None:
    st.subheader(cond.shop_name or "抽出された条件")
    if cond.courses:
        for c in cond.courses:
            st.write(
                f"- {c.minutes}分コース バック: {back_range(c.back_min, c.back_max)}"
            )
    else:
        st.write("- コース別バック: 未記載")
    if cond.clients_per_day_min or cond.clients_per_day_max:
        low = cond.clients_per_day_min
        high = cond.clients_per_day_max
        if low and high:
            clients = f"{low}〜{high}人"
        elif high:
            clients = f"〜{high}人"
        else:
            clients = f"{low}人〜"
        avg = f" / 平均{cond.avg_minutes}分" if cond.avg_minutes else ""
        st.write(f"- 1日の接客数（求人表記）: {clients}{avg}")
    st.write(f"- 体験入店の日給: {yen(cond.trial_daily_pay)}")
    if cond.dekasegi_guarantee:
        hours = f"{cond.dekasegi_hours}時間勤務で" if cond.dekasegi_hours else ""
        st.write(f"- 出稼ぎ保証: {hours}{yen(cond.dekasegi_guarantee)}")
    st.write(f"- 通常在籍時の保証額: {yen(cond.regular_guarantee)}")
    st.write(f"- 雑費など1日に引かれる金額: {yen(cond.daily_deduction)}")
    if cond.work_hours_text:
        parts = list(dict.fromkeys(
            p.strip()
            for p in cond.work_hours_text.replace("；", ";").split(";")
            if p.strip()
        ))
        if len(parts) <= 1:
            st.write(f"- 勤務時間（求人表記）: {cond.work_hours_text}")
        else:
            st.write("- 勤務時間（求人表記）:")
            for part in parts:
                st.write(f"    - {part}")
    for warning in cond.contradictions:
        st.warning(warning)


def render_qa(cond: Conditions, sliced: str) -> None:
    st.subheader("この求人について質問する")
    api_key = get_api_key()
    if not api_key:
        st.info("質問応答にはGroq APIキーの設定が必要です（Streamlit Secretsの GROQ_API_KEY）。")
        return
    history: list[dict] = st.session_state.setdefault("qa_history", [])
    for msg in history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    question = st.chat_input("例: 保証はいくらですか？ 5本入ったら日給は？")
    if not question:
        return
    if st.session_state.get("qa_count", 0) >= MAX_QUESTIONS_PER_SESSION:
        st.warning("このセッションの質問上限に達しました。再読み込みしてください。")
        return
    st.session_state["qa_count"] = st.session_state.get("qa_count", 0) + 1
    with st.chat_message("user"):
        st.write(question)
    try:
        answer = answer_question(api_key, get_model(), cond, sliced, history, question)
    except Exception as exc:
        answer = f"回答できませんでした: {exc}"
    with st.chat_message("assistant"):
        st.write(answer)
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})


def render_listing(shops: list[dict], total: int | None = None) -> None:
    st.subheader("店舗一覧（体験入店の日給）")
    count = f"全{total}件中{len(shops)}件" if total else f"{len(shops)}件"
    found = sum(1 for s in shops if s["trial_daily_pay"])
    missing = sum(1 for s in shops if not s["trial_daily_pay"] and not s["error"])
    failed = sum(1 for s in shops if s["error"])
    st.caption(
        f"一覧の掲載店舗{count}について、各店舗ページから体験入店の日給を抽出し、"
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
    st.set_page_config(page_title="ソープ求人 日給シミュレータ", page_icon="🧮")
    st.markdown(
        "<style>.st-key-job_url [data-testid=\"InputInstructions\"]"
        " { display: none; }</style>",
        unsafe_allow_html=True,
    )
    st.title("ソープ求人 日給シミュレータ")
    st.caption(
        "求人URLを入力すると、記載条件を抽出し、"
        "その求人内容に基づいて質問に答えます。"
        "エリア一覧ページのURLでは、各店舗の店名と体験入店の日給を抽出します。"
        "未記載の条件は推測で埋めません。"
        "18歳未満の方は利用できません。入力URLと履歴は保存されません。"
    )

    text: str | None = None
    listing: dict | None = None
    with st.form("url_form", enter_to_submit=False, border=False):
        url = st.text_input(
            "求人情報のURL", placeholder="https://example.com/job/", key="job_url"
        )
        submitted = st.form_submit_button("条件を抽出", type="primary")
    if submitted and not url:
        st.warning("URLを入力してください。")
    if submitted and url:
        if st.session_state.get("extract_count", 0) >= MAX_EXTRACTIONS_PER_SESSION:
            st.warning("このセッションの抽出上限に達しました。再読み込みしてください。")
        else:
            st.session_state["extract_count"] = (
                st.session_state.get("extract_count", 0) + 1
            )
            try:
                with st.spinner("求人ページを取得しています…"):
                    html = fetch_page_html(url)
                if len(parse_shop_links(html, url)) >= 3:
                    # エリア一覧ページ: 全ページの店舗を集め、体入日給の高い順に
                    with st.spinner("一覧の全ページから店舗を集めています…"):
                        shops, total = collect_listing_shops(html, url)
                    progress_bar = st.progress(0.0, text="各店舗ページを確認しています…")
                    results = fetch_shop_trial_pays(
                        shops,
                        progress=lambda i, n: progress_bar.progress(
                            i / n, text=f"各店舗ページを確認しています… {i}/{n}件"
                        ),
                    )
                    progress_bar.empty()
                    listing = {"shops": sort_by_trial_pay(results), "total": total}
                else:
                    text = html_to_text(html)
            except FetchError as exc:
                st.error(str(exc))

    if listing is not None:
        st.session_state["listing"] = listing
        st.session_state.pop("conditions", None)
    if text:
        with st.spinner("条件を抽出しています…"):
            cond, sliced = run_extraction(text)
        st.session_state["conditions"] = cond
        st.session_state["sliced"] = sliced
        st.session_state["qa_history"] = []
        st.session_state["qa_count"] = 0
        st.session_state.pop("listing", None)

    if st.session_state.get("listing"):
        saved = st.session_state["listing"]
        render_listing(saved["shops"], saved["total"])
    cond: Conditions | None = st.session_state.get("conditions")
    if cond:
        render_conditions(cond)
        render_qa(cond, st.session_state.get("sliced", ""))


if __name__ == "__main__":
    main()
