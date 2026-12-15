import json
from types import SimpleNamespace

import pytest

import automated_eval


def _client_with_scores(scores):
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(scores))
        )]
    )
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )


def test_evaluate_response_validates_scores_without_network(monkeypatch):
    score_data = {
        criterion: {"score": 8, "reason": "Good"}
        for criterion in automated_eval.CRITERIA
    }
    monkeypatch.setattr(
        automated_eval,
        "get_client",
        lambda: _client_with_scores(score_data)
    )

    result = automated_eval.evaluate_response(
        "test-model",
        "order_tracking",
        "Aap My Orders page par order track kar sakte hain."
    )

    assert result["average_score"] == 8
    assert result["scenario"] == "order_tracking"


def test_evaluate_response_rejects_boolean_score(monkeypatch):
    score_data = {
        criterion: {"score": True, "reason": "invalid"}
        for criterion in automated_eval.CRITERIA
    }
    monkeypatch.setattr(
        automated_eval,
        "get_client",
        lambda: _client_with_scores(score_data)
    )

    with pytest.raises(ValueError, match="Invalid score"):
        automated_eval.evaluate_response(
            "test-model",
            "order_tracking",
            "Response"
        )
