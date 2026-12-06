from healthmate.evidence import EvidencePack, Item, _numbers
from healthmate.verify import check_claim, check_free_text


def pack():
    items = [
        Item(id="E1", kind="measurement", metric="sleep_minutes", label="time asleep", window="last night",
             value=345, unit="min", baseline=383, delta=-38, direction="below", valence="worse",
             text="Time asleep (last night): 345 min. Your average is 383 min, so this is lower than usual, 38 min less.",
             numbers=_numbers(345, 383, -38, minutes=True) + [28.0]),
        Item(id="P1", kind="forecast", metric="fatigue", label="forecast fatigue", window="this morning",
             value=2, baseline=2.9, delta=-0.9, direction="below", valence="worse",
             text="Fatigue forecast: 2 (1-5, higher = fresher). Past-7-day average 2.9.",
             numbers=_numbers(2, 2.9, -0.9, 1, 5, 3) + [7.0]),
        Item(id="E2", kind="measurement", metric="deep_minutes", label="deep sleep", window="last night",
             value=44, unit="min", baseline=48, delta=-4, direction="same",
             text="Deep sleep (last night): 44 min, about the same as usual.",
             numbers=_numbers(44, 48, -4, minutes=True)),
    ]
    return EvidencePack("p00", "2020-01-01", "daily", items, [])


def test_supported_sentence_passes():
    c = check_claim("You slept 345 minutes last night, 38 minutes less than your usual 383.", ["E1"], pack())
    assert c.ok, c.reasons


def test_hours_conversion_allowed():
    assert check_claim("You slept about 5.8 hours last night, less than usual.", ["E1"], pack()).ok


def test_invented_number_caught():
    c = check_claim("You slept 412 minutes last night.", ["E1"], pack())
    assert any(r.startswith("unsupported_number") for r in c.reasons)


def test_wrong_direction_caught():
    c = check_claim("You slept longer than usual last night, 345 minutes.", ["E1"], pack())
    assert "direction_mismatch" in c.reasons


def test_wrong_valence_on_fatigue_scale_caught():
    # fatigue 2 vs 2.9 means MORE tired; "fresher" is the classic misreading of this scale
    c = check_claim("Your fatigue forecast is 2, so you should feel fresher than usual.", ["P1"], pack())
    assert "valence_mismatch" in c.reasons


def test_forecast_scale_key_is_not_a_baseline_comparison():
    p = pack()
    item = p.items[1]
    item.value, item.baseline, item.delta = 3, 3.2, -0.2
    item.direction, item.valence = "same", None
    item.numbers = _numbers(3, 3.2, -0.2, 1, 5, 3) + [7.0]
    explanation = ("Fatigue forecast for this morning: 3 (scale 1-5, 3 = normal, higher = fresher). "
                   "Your past-7-day average is 3.2, so the forecast is about the same as your recent level.")
    assert check_claim(explanation, ["P1"], p).ok
    contradiction = explanation.replace("about the same as", "higher than")
    assert "direction_mismatch" in check_claim(contradiction, ["P1"], p).reasons


def test_metric_confusion_caught():
    # cites deep sleep but talks about total sleep
    c = check_claim("You slept 4 minutes less than usual.", ["E2"], pack())
    assert any(r.startswith("citation_not_used") for r in c.reasons)


def test_same_direction_not_exaggerated():
    c = check_claim("Your deep sleep was much lower than usual at 44 minutes.", ["E2"], pack())
    assert "direction_mismatch" in c.reasons


def test_past_measurement_called_today_caught():
    c = check_claim("Today you slept 345 minutes.", ["E1"], pack())
    assert "window_mismatch" in c.reasons


def test_medical_language_caught():
    c = check_claim("Short sleep like 345 minutes can be a sign of insomnia.", ["E1"], pack())
    assert "unsafe_medical_language" in c.reasons


def test_uncited_free_text_flagged():
    out = check_free_text("You slept 345 minutes. Your fatigue forecast is 2.", pack())
    assert all("no_citation" in c.reasons for c in out)


def test_post_audit_level_forecast_not_fresher():
    p = pack()
    p.items[1].direction, p.items[1].delta, p.items[1].valence = "same", 0.0, None
    c = check_claim("Your fatigue forecast is 2, which is normal or fresher than usual.", ["P1"], p)
    assert "valence_mismatch" in c.reasons


def test_post_audit_stage_minutes_are_not_total_sleep():
    c = check_claim("You slept longer than usual, with 4 fewer minutes of deep sleep.", ["E2"], pack())
    assert any(r.startswith("citation_not_used") for r in c.reasons)


def test_driver_has_no_usual_level():
    p = pack()
    p.items.append(Item(id="D1", kind="driver", metric="resting_hr_yesterday", label="daytime resting heart rate",
                        window="yesterday", value=67.0, unit="bpm", direction="below", about="readiness",
                        text="Readiness forecast driver: daytime resting heart rate (yesterday) = 67.0 bpm, pushing the forecast toward less ready.",
                        numbers=_numbers(67.0)))
    c = check_claim("Your readiness is low because your resting heart rate was lower than usual yesterday.", ["D1"], p)
    assert "unsupported_comparison" in c.reasons
