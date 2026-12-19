import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("SUCCESS", 1.0),
        ("Both parts are complete.\nVerdict: **SUCCESS**.", 1.0),
        ("I initially considered NOT SUCCESS.\nFinal verdict: 'SUCCESS'", 1.0),
        ("NOT SUCCESS", 0.0),
        ("Verdict: UNSUCCESSFUL", 0.0),
        ("Verdict: NOT\nSUCCESS", 0.0),
        ("Verdict: NOT **SUCCESS**", 0.0),
        ("The page says SUCCESS, but the evidence is inconclusive.", 0.0),
        ("No verdict available.", 0.0),
    ],
)
def test_webvoyager_scores_only_the_final_verdict(tmp_path, reply, expected):
    from webeval.benchmarks.webvoyager.webvoyager import WebVoyagerBenchmark
    from webeval.trajectory import FinalAnswer

    client = SimpleNamespace(
        create=AsyncMock(return_value=SimpleNamespace(content=reply))
    )
    benchmark = WebVoyagerBenchmark(
        str(tmp_path), eval_method="gpt_eval", model_client=client
    )

    score, explanation = asyncio.run(
        benchmark.gpt_evaluator_async({"question": "Find the title"}, FinalAnswer())
    )

    assert score == expected
    assert explanation == reply


def test_missing_verdict_is_distinct_from_explicit_failure():
    from webeval.benchmarks.webvoyager.gpt_eval import parse_verdict

    assert parse_verdict("No verdict available.") is None
    assert parse_verdict("NOT SUCCESS") == 0
