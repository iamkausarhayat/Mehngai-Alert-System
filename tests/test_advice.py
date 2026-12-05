"""
tests/test_advice.py  (Student C: tests for src/advice.py)

Run all tests from the project folder with:
    py -m pytest -v
Run only this file:
    py -m pytest tests/test_advice.py -v
"""

import pytest

from src.advice import BUY, OK, THRESHOLD, WAIT, give_advice


@pytest.mark.parametrize("change, expected", [
    (9.1, BUY),      # big rise
    (2.01, BUY),     # just above the limit
    (2.0, OK),       # exactly on the limit is NOT big
    (0.0, OK),
    (-2.0, OK),      # exactly on the limit is NOT big
    (-2.01, WAIT),   # just below the limit
    (-10.0, WAIT),   # big fall
])
def test_advice_for_different_changes(change, expected):
    verdict, _ = give_advice(change)
    assert verdict == expected


def test_default_threshold_is_two_percent():
    assert THRESHOLD == 2.0


def test_returns_a_verdict_and_a_message():
    result = give_advice(5.0)
    assert isinstance(result, tuple) and len(result) == 2
    verdict, message = result
    assert verdict in (BUY, WAIT, OK)
    assert isinstance(message, str) and len(message) > 0


def test_message_contains_the_percentage():
    assert "9.1%" in give_advice(9.1)[1]
    assert "3.7%" in give_advice(-3.7)[1]


def test_a_bigger_threshold_changes_the_advice():
    assert give_advice(3.0, threshold=5.0)[0] == OK
    assert give_advice(6.0, threshold=5.0)[0] == BUY
    assert give_advice(-6.0, threshold=5.0)[0] == WAIT


def test_negative_threshold_is_rejected():
    with pytest.raises(ValueError):
        give_advice(1.0, threshold=-1)
