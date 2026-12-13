"""ソープ求人 日給シミュレータ (Streamlit + Groq)

URLを入力すると求人条件を抽出し、日給シミュレーション結果と
その求人内容に基づく質問応答を出力する。

APIキーは Streamlit Secrets の GROQ_API_KEY、または環境変数から読む。
コードやリポジトリには絶対に書かない。
"""

from __future__ import annotations

import os

import streamlit as st

from core import (
    DEFAULT_MODEL,
    Conditions,
    FetchError,
    answer_question,
    extract_with_groq,
    extract_with_regex,
    fetch_page_text,
    simulate,
    slice_relevant_text,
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


def run_extraction(text: str) -> tuple[Conditions, str]:
    sliced = slice_relevant_text(text)
    api_key = get_api_key()
    if api_key:
        try:
            return extract_with_groq(api_key, get_model(), sliced), sliced
        except Exception as exc:  # fall back to deterministic extraction
            st.warning(f"Groq抽出に失敗したため簡易抽出に切り替えました: {exc}")
    return extract_with_regex(text), sliced


def render_conditions(cond: Conditions) -> None:
    st.subheader("抽出された条件")
    if cond.courses:
        for c in cond.courses:
            st.write(
                f"- {c.minutes}分コース バック: {yen(c.back_min)}〜{yen(c.back_max)}"
            )
    else:
        st.write("- コース別バック: 未記載")
    if cond.clients_per_day_min or cond.clients_per_day_max:
        st.write(
            f"- 1日の接客数（求人表記）: {cond.clients_per_day_min}〜"
            f"{cond.clients_per_day_max}人 / 平均{cond.avg_minutes}分"
        )
    st.write(f"- 体験入店の日給: {yen(cond.trial_daily_pay)}")
    if cond.dekasegi_guarantee:
        st.write(
            f"- 出稼ぎ保証: {cond.dekasegi_hours}時間勤務で{yen(cond.dekasegi_guarantee)}"
        )
    st.write(f"- 通常在籍時の保証額: {yen(cond.regular_guarantee)}")
    st.write(f"- 雑費など1日に引かれる金額: {yen(cond.daily_deduction)}")
    if cond.work_hours_text:
        st.write(f"- 勤務時間（求人表記）: {cond.work_hours_text}")
    for warning in cond.contradictions:
        st.warning(warning)


def render_simulator(cond: Conditions) -> None:
    st.subheader("日給シミュレーション結果")
    if not cond.courses:
        st.info("コース別バックが未記載のため試算できません。下の確認質問を店に聞いてください。")
        return
    labels = [f"{c.minutes}分コース" for c in cond.courses]
    idx = st.selectbox("コース", range(len(labels)), format_func=lambda i: labels[i])
    course = cond.courses[idx]

    col1, col2 = st.columns(2)
    with col1:
        deduction = st.number_input(
            "1日に引かれる金額（雑費など・円）",
            min_value=0,
            value=int(cond.daily_deduction or 0),
            step=500,
            help="未記載の場合は0のままです。実際の手取りはこの分だけ下がります。",
        )
    with col2:
        guarantee = st.number_input(
            "通常在籍時の保証額（円）",
            min_value=0,
            value=int(cond.regular_guarantee or 0),
            step=1000,
            help="未記載の場合は0のままです。体入・出稼ぎの保証とは別制度です。",
        )

    counts = [3, 5, 8]
    rows = simulate(course, counts, int(deduction), int(guarantee) or None)
    note = "雑費控除後" if deduction else "雑費控除前（雑費は未記載）"
    st.write(f"{course.minutes}分コース（{note}）")
    for row in rows:
        st.write(f"- {row['count']}本: {row['low']:,}〜{row['high']:,}円")
    if cond.trial_daily_pay:
        st.write(f"体験入店: 日給{cond.trial_daily_pay:,}円")
    if cond.dekasegi_guarantee:
        st.write(
            f"出稼ぎ（{cond.dekasegi_hours}時間勤務）: {cond.dekasegi_guarantee:,}円保証"
        )

    if cond.missing_questions:
        st.subheader("店に確認すべき質問")
        for q in cond.missing_questions:
            st.write(f"- {q}")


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


def main() -> None:
    st.set_page_config(page_title="ソープ求人 日給シミュレータ", page_icon="🧮")
    st.title("ソープ求人 日給シミュレータ")
    st.caption(
        "求人URLを入力すると、記載条件を抽出して日給を試算し、"
        "その求人内容に基づいて質問に答えます。未記載の条件は推測で埋めません。"
        "18歳未満の方は利用できません。入力URLと履歴は保存されません。"
    )

    tab_url, tab_text = st.tabs(["URL入力", "本文貼り付け"])
    text: str | None = None
    with tab_url:
        url = st.text_input("求人情報のURL", placeholder="https://example.com/job/")
        if st.button("シミュレーションを作成", type="primary", disabled=not url):
            if st.session_state.get("extract_count", 0) >= MAX_EXTRACTIONS_PER_SESSION:
                st.warning("このセッションの抽出上限に達しました。再読み込みしてください。")
            else:
                st.session_state["extract_count"] = (
                    st.session_state.get("extract_count", 0) + 1
                )
                try:
                    with st.spinner("求人ページを取得しています…"):
                        text = fetch_page_text(url)
                except FetchError as exc:
                    st.error(str(exc))
    with tab_text:
        pasted = st.text_area("求人ページの本文", height=200)
        if st.button("貼り付け本文で作成", disabled=not pasted):
            text = pasted

    if text:
        with st.spinner("条件を抽出しています…"):
            cond, sliced = run_extraction(text)
        st.session_state["conditions"] = cond
        st.session_state["sliced"] = sliced
        st.session_state["qa_history"] = []
        st.session_state["qa_count"] = 0

    cond: Conditions | None = st.session_state.get("conditions")
    if cond:
        render_conditions(cond)
        render_simulator(cond)
        render_qa(cond, st.session_state.get("sliced", ""))


if __name__ == "__main__":
    main()
