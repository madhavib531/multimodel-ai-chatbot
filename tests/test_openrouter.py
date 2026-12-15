import csv

import chat_compare


def test_save_results_replaces_matching_benchmark_record(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_compare, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(chat_compare, "RESPONSES_DIR", tmp_path / "responses")

    original = {
        "model": "openai/gpt-4.1",
        "scenario": "order_tracking",
        "response": "First result",
        "latency_ttfb": 1.0,
        "latency_full": 2.0,
        "tokens_in": 10,
        "tokens_out": 20,
        "cost": 0.001
    }
    other = {
        **original,
        "model": "cohere/command-a-plus",
        "response": "Other result"
    }
    updated = {
        **original,
        "response": "Updated result",
        "latency_ttfb": 1.5
    }

    chat_compare.save_results(original)
    chat_compare.save_results(other)
    chat_compare.save_results(updated)

    with (tmp_path / "cost_latency.csv").open(
        newline="",
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    matching = [
        row for row in rows
        if row["model"] == original["model"]
        and row["scenario"] == original["scenario"]
    ]
    assert len(matching) == 1
    assert matching[0]["latency_ttfb"] == "1.5"
    assert (tmp_path / "responses" / "openai_gpt-4.1_order_tracking.txt").read_text(
        encoding="utf-8"
    ) == "Updated result"
