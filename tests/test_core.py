import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core
from core import extract_with_groq, extract_with_regex, simulate, slice_relevant_text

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
    cond = extract_with_groq("dummy", "model", "60分バック12,000円")
    assert "60分バック12,000円" in captured["prompt"]
    assert '"courses"' in captured["prompt"]
    assert cond.courses[0].back_max == 17200
