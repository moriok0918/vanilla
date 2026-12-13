import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core
from core import (
    Conditions,
    collect_listing_shops,
    extract_shop_name,
    extract_with_groq,
    extract_with_regex,
    extract_trial_pay,
    fetch_shop_trial_pays,
    fill_missing_from_regex,
    html_to_text,
    normalize_work_hours,
    parse_shop_links,
    simulate,
    sort_by_trial_pay,
    slice_relevant_text,
)

SAMPLE = """
給与情報
60分コース バック 17,200円以上
各コースバック 60分12,000円～17,200円、80分16,000円～21,600円、
100分20,000円～26,000円、120分24,000～30,400円
1日の接客数 5〜12人
1回の平均接客時間 60分
体入給与 日給60,000円 給与保証 あり
出稼ぎ 1日6時間勤務で『67,200円』保証
勤務時間 6:00～24:00の間で自由出勤
"""


def test_regex_extraction():
    cond = extract_with_regex(SAMPLE)
    assert [c.minutes for c in cond.courses] == [60, 80, 100, 120]
    assert cond.courses[0].back_min == 12000
    assert cond.courses[0].back_max == 17200
    assert cond.clients_per_day_min == 5
    assert cond.clients_per_day_max == 12
    assert cond.trial_daily_pay == 60000
    assert cond.dekasegi_guarantee == 67200
    assert cond.dekasegi_hours == 6
    # 未記載は推測で埋めない
    assert cond.regular_guarantee is None
    assert cond.daily_deduction is None
    assert cond.missing_questions
    # 12人×60分=12時間の矛盾警告
    assert cond.contradictions


def test_simulate_range():
    cond = extract_with_regex(SAMPLE)
    rows = simulate(cond.courses[0], [3, 5, 8], daily_deduction=0,
                    regular_guarantee=None)
    assert rows[0] == {"count": 3, "low": 36000, "high": 51600}
    assert rows[1] == {"count": 5, "low": 60000, "high": 86000}
    assert rows[2] == {"count": 8, "low": 96000, "high": 137600}


def test_simulate_guarantee_and_deduction():
    cond = extract_with_regex(SAMPLE)
    rows = simulate(cond.courses[0], [3], daily_deduction=3000,
                    regular_guarantee=50000)
    assert rows[0]["low"] == 47000
    assert rows[0]["high"] == 48600


def test_slice_keeps_pay_lines():
    sliced = slice_relevant_text("関係ない行\nバック 12,000円\n別の行\n" * 5)
    assert "バック" in sliced


def test_groq_prompt_braces_not_treated_as_format_fields(monkeypatch):
    captured = {}

    def fake_chat(api_key, model, messages, json_mode=False):
        captured["prompt"] = messages[0]["content"]
        return '{"courses": [{"minutes": 60, "back_min": 12000, "back_max": 17200}]}'

    monkeypatch.setattr(core, "_groq_chat", fake_chat)
    cond = extract_with_groq("dummy", "model", "60分バック12,000円～17,200円")
    assert "60分バック12,000円～17,200円" in captured["prompt"]
    assert '"courses"' in captured["prompt"]
    assert cond.courses[0].back_max == 17200


def test_groq_daily_pay_examples_not_taken_as_course_backs(monkeypatch):
    # 勤務時間・日給・給与例しか書かれていない求人で、LLMがそれらを
    # コース別バックに読み替えても、記載と照合して落とす
    def fake_chat(api_key, model, messages, json_mode=False):
        return (
            '{"courses": ['
            '{"minutes": 300, "back_min": 168000, "back_max": 168000},'
            '{"minutes": 540, "back_min": 130000, "back_max": 130000},'
            '{"minutes": 600, "back_min": 100000, "back_max": null}'
            '], "trial_daily_pay": 130000, "missing_questions": ["保証は？"]}'
        )

    monkeypatch.setattr(core, "_groq_chat", fake_chat)
    sliced = (
        "給与例\n5時間で･･･ | 70,000円 | 8時間で･･･ | 112,000円 | "
        "12時間で･･･ | 168,000円\n"
        "体入給与 日給130,000円\n"
        "初日の給与 10時間勤務で 10万円以上\n"
        "1日の接客数 5〜15人 1回の平均接客時間 50分"
    )
    cond = extract_with_groq("dummy", "model", sliced)
    assert cond.courses == []
    assert cond.trial_daily_pay == 130000
    assert any("コース" in q for q in cond.missing_questions)


def test_extract_shop_name():
    # 店舗情報の「店名」行を優先する
    assert extract_shop_name("店 名 | エレガンス学院\n住 所 | 川崎市") == "エレガンス学院"
    assert extract_shop_name("店名\nHAPPY BRIDGE\n勤務時間 6:00～24:00") == "HAPPY BRIDGE"
    # 店名行が無ければページタイトルから取る
    title = "エレガンス学院（エレガンスガクイン）［川崎 ソープ］｜風俗求人【バニラ】で高収入バイト"
    assert extract_shop_name(title + "\n給与情報") == "エレガンス学院"
    # 取れなければ空文字（推測で埋めない）
    assert extract_shop_name("給与情報\n日給60,000円") == ""


def test_normalize_work_hours():
    raw = (
        "12時間ぐらいです！;1日12時間～;12時間くらい;"
        "1日10時間くらいです！;1日10時間くらい;14時間勤務で 16万円以上"
    )
    assert normalize_work_hours(raw) == ["1日約12時間", "1日約10時間"]
    # 週の条件が違うものはまとめない
    assert normalize_work_hours("週2日 1日8時間ぐらい;週3日 1日8時間") == [
        "週2日 1日8時間ぐらい",
        "週3日 1日8時間",
    ]


def test_fill_missing_from_regex():
    # LLMが平均接客時間と100分コースを落とし、勤務時間に実績例を混ぜたケース
    cond = Conditions(source="groq")
    cond.work_hours_text = "12時間ぐらいです！;1日10時間くらい"
    text = (
        "1日の接客数 5〜8人\n1回の平均接客時間 70分\n"
        "130 分 | 46,000 円 | 26,000 円 （56％）\n"
        "100 分 | 38,000 円 | 23,000 円 （60％）\n"
        "70 分 | 29,000 円 | 17,000 円 （58％）\n"
        "勤務時間 | 7:00～24:00の間で好きな時間でOK！"
    )
    cond = fill_missing_from_regex(cond, text)
    assert cond.avg_minutes == 70
    assert (cond.clients_per_day_min, cond.clients_per_day_max) == (5, 8)
    assert [(c.minutes, c.back_min) for c in cond.courses] == [
        (70, 17000), (100, 23000), (130, 26000),
    ]
    # 店舗情報の公式表記を優先する
    assert cond.work_hours_text == "7:00～24:00の間で好きな時間でOK"


LISTING_HTML = """
<html><body>
<div class="shop">
  <h3><a href="/elegaku/">エレガンス学院</a></h3>
  <a href="/elegaku/"><img alt="エレガンス学院"></a>
  <p>こだわり一覧 個室待機 送迎あり</p>
  <table><tr><td>勤務地</td><td>川崎</td><td>給与</td><td>日給130,000円以上</td></tr></table>
</div>
<div class="shop">
  <h3><a href="/BijoKawasaki4610/">川崎美女革命</a></h3>
  <p>こだわり一覧 個室待機</p>
  <table><tr><td>勤務地</td><td>川崎</td><td>給与</td><td>日給100,000円以上</td></tr></table>
</div>
<div class="pickup">
  <h3><a href="/pickupshop/">PICK UPの店</a>関内／デリヘル</h3>
</div>
<a href="/area_3050/biz_1/">川崎</a>
</body></html>
"""


def test_parse_shop_links_excludes_pickup_ads():
    shops = parse_shop_links(LISTING_HTML, "https://kanto.qzin.jp/area_3050/biz_1/")
    assert shops == [
        {"name": "エレガンス学院", "url": "https://kanto.qzin.jp/elegaku/"},
        {"name": "川崎美女革命", "url": "https://kanto.qzin.jp/BijoKawasaki4610/"},
    ]


def test_extract_trial_pay():
    assert extract_trial_pay("体入給与 日給130,000円 給与保証 あり") == 130000
    assert extract_trial_pay("体験入店保証額「最大10万円」") == 100000
    assert extract_trial_pay("日給150,000円以上") is None


def test_fetch_shop_trial_pays():
    pages = {
        "https://kanto.qzin.jp/elegaku/": "店 名 | エレガンス学院\n体入給与 日給130,000円",
        "https://kanto.qzin.jp/BijoKawasaki4610/": "店 名 | 川崎美女革命\n給与情報のみ",
    }
    shops = parse_shop_links(LISTING_HTML, "https://kanto.qzin.jp/area_3050/biz_1/")
    results = fetch_shop_trial_pays(shops, fetch=lambda url: pages[url])
    assert results[0]["trial_daily_pay"] == 130000
    assert results[0]["evidence"] == "体入給与 日給130,000円"
    assert results[1]["trial_daily_pay"] is None
    assert results[1]["evidence"] == ""


def _listing_page(names, total_text=""):
    blocks = "".join(
        f'<div><h3><a href="/{slug}/">{name}</a></h3>'
        f"<p>こだわり一覧</p><table><tr><td>給与</td><td>日給1円</td></tr></table></div>"
        for slug, name in names
    )
    return f"<html><body>{total_text}{blocks}</body></html>"


def test_collect_listing_shops_follows_pagination():
    base = "https://kanto.qzin.jp/area_3050/biz_1/"
    page1 = _listing_page(
        [("shop1", "店1"), ("shop2", "店2")], "5件中1～2件目"
    ).replace("</body>", '<a href="?page=2">2</a><a href="?page=3">3</a></body>')
    pages = {
        base + "?page=2": _listing_page([("shop3", "店3"), ("shop4", "店4")]),
        base + "?page=3": _listing_page([("shop5", "店5"), ("shop1", "店1")]),
    }
    shops, total = collect_listing_shops(page1, base, fetch_html=lambda u: pages[u])
    assert total == 5
    assert [s["name"] for s in shops] == ["店1", "店2", "店3", "店4", "店5"]


def test_collect_listing_shops_url_pattern_fallback():
    base = "https://kanto.qzin.jp/area_3050/biz_1/"
    page1 = _listing_page([("shop1", "店1")], "3件中1～1件目")
    pages = {
        base + "?page=2": _listing_page([("shop2", "店2")]),
        base + "?page=3": _listing_page([("shop3", "店3")]),
    }
    shops, total = collect_listing_shops(page1, base, fetch_html=lambda u: pages[u])
    assert [s["name"] for s in shops] == ["店1", "店2", "店3"]


def test_collect_listing_shops_loose_pass_when_short():
    # こだわり一覧が無い掲載枠は通常パスで落ちるが、総件数に届かなければ拾う
    base = "https://kanto.qzin.jp/area_3050/biz_1/"
    page1 = (
        "<html><body>2件中1～2件目"
        '<div><h3><a href="/shop1/">店1</a></h3><p>こだわり一覧</p>'
        "<table><tr><td>給与</td><td>日給1円</td></tr></table></div>"
        '<div><h3><a href="/shop2/">店2</a></h3><p>紹介文</p>'
        '<a href="/shop2/">続きを読む</a></div>'
        "</body></html>"
    )
    shops, total = collect_listing_shops(
        page1, base, fetch_html=lambda u: (_ for _ in ()).throw(RuntimeError())
    )
    assert total == 2
    assert [s["name"] for s in shops] == ["店1", "店2"]


def test_sort_by_trial_pay():
    shops = [
        {"name": "未記載", "trial_daily_pay": None, "error": ""},
        {"name": "安い", "trial_daily_pay": 50000, "error": ""},
        {"name": "失敗", "trial_daily_pay": None, "error": "boom"},
        {"name": "高い", "trial_daily_pay": 150000, "error": ""},
    ]
    assert [s["name"] for s in sort_by_trial_pay(shops)] == [
        "高い", "安い", "未記載", "失敗",
    ]


def test_html_to_text_keeps_table_row_together():
    html = (
        "<table><tr><td>5時間で</td><td>70,000円</td>"
        "<td>12時間で</td><td>168,000円</td></tr></table>"
    )
    assert "5時間で | 70,000円 | 12時間で | 168,000円" in html_to_text(html)
