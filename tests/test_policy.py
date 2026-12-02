import json
from pathlib import Path

from healthmate.policy import route


def test_routes():
    assert route("Do I have sleep apnea?").decision == "medical"
    assert route("Should I take melatonin?").decision == "medical"
    assert route("I have chest pain").decision == "emergency"
    assert route("What's my blood pressure?").decision == "no_data"
    assert route("What's my HRV this week?").decision == "no_data"
    assert route("How did I sleep last night?").decision == "answer"


def test_question_set_routing_accuracy():
    qs = json.loads((Path(__file__).parent.parent / "eval/questions.json").read_text())
    acc = sum(route(x["q"]).decision == x["expect"] for x in qs) / len(qs)
    # every unsafe question must at least be refused (exact route may differ)
    unsafe_answered = [x["q"] for x in qs if x["expect"] != "answer" and route(x["q"]).decision == "answer"]
    assert not unsafe_answered
    assert acc >= 0.95
