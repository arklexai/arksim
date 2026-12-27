# SPDX-License-Identifier: Apache-2.0
"""Tests for arksim.evaluator.evaluate.evaluate_turn."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from arksim.evaluator import evaluate as evaluate_module
from arksim.evaluator.base_metric import (
    ChatMessage,
    QualitativeMetric,
    QualResult,
    QuantitativeMetric,
    QuantResult,
    ScoreInput,
)
from arksim.evaluator.entities import TurnItem
from arksim.evaluator.evaluate import evaluate_turn
from arksim.evaluator.utils.enums import AgentMetrics, EvaluationOutcomes
from arksim.evaluator.utils.schema import QualSchema, ScoreSchema
from arksim.llms.chat.base.usage import track_usage, usage_run, usage_tags
from arksim.simulation_engine.tool_types import ToolCall


def _mock_llm(score: int = 4) -> MagicMock:
    """Mock LLM that returns ScoreSchema for quant calls and QualSchema for qual calls."""
    llm = MagicMock()

    def _side_effect(
        messages: list, schema: type | None = None, **kw: object
    ) -> object:
        if schema is QualSchema:
            return QualSchema(label="no failure", reason="fine")
        return ScoreSchema(score=score, reason="ok")

    llm.call.side_effect = _side_effect
    return llm


def _turn_item() -> TurnItem:
    msgs = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="hello"),
    ]
    return TurnItem(
        chat_id="c1",
        turn_id=0,
        current_turn=msgs,
        conversation_history=msgs,
        system_prompt="sys",
        knowledge=["k1"],
        profile="profile",
        user_goal="goal",
    )


class TestEvaluateTurn:
    def test_all_builtins_run(self) -> None:
        llm = _mock_llm(score=4)
        result = evaluate_turn(llm, _turn_item())
        assert result.turn_id == 0
        assert len(result.scores) == 5
        assert result.turn_score > 0
        names = {s.name for s in result.scores}
        assert "helpfulness" in names
        assert "verbosity" in names

    def test_metrics_to_run_filters(self) -> None:
        llm = _mock_llm(score=4)
        result = evaluate_turn(
            llm, _turn_item(), metrics_to_run=["helpfulness", "coherence"]
        )
        names = {s.name for s in result.scores}
        assert names == {"helpfulness", "coherence"}

    def test_good_scores_still_run_behavior_failure(self) -> None:
        llm = _mock_llm(score=5)
        result = evaluate_turn(llm, _turn_item())
        assert result.turn_behavior_failure == "no failure"

    def test_behavior_failure_runs_without_other_metrics(self) -> None:
        llm = _mock_llm()
        result = evaluate_turn(
            llm, _turn_item(), metrics_to_run=["agent_behavior_failure"]
        )
        assert result.scores == []
        assert result.turn_behavior_failure == "no failure"

    def test_behavior_failure_not_selected_is_skipped(self) -> None:
        llm = _mock_llm(score=1)
        result = evaluate_turn(llm, _turn_item(), metrics_to_run=["helpfulness"])
        assert (
            result.turn_behavior_failure
            == EvaluationOutcomes.SKIPPED_GOOD_PERFORMANCE.value
        )

    def test_low_scores_trigger_behavior_failure(self) -> None:
        llm = MagicMock()
        # Return low score for quant metrics, then QualSchema for behavior failure
        llm.call.side_effect = [
            ScoreSchema(score=1, reason="bad"),  # helpfulness
            ScoreSchema(score=1, reason="bad"),  # coherence
            ScoreSchema(score=1, reason="bad"),  # verbosity
            ScoreSchema(score=1, reason="bad"),  # relevance
            ScoreSchema(score=1, reason="bad"),  # faithfulness
            QualSchema(label="repetition", reason="repeated"),  # behavior failure
        ]
        result = evaluate_turn(llm, _turn_item())
        assert result.turn_behavior_failure == "repetition"

    def test_no_metrics(self) -> None:
        llm = _mock_llm()
        result = evaluate_turn(llm, _turn_item(), metrics_to_run=["nonexistent"])
        assert result.scores == []
        assert result.turn_score == -1

    def test_num_workers_limits_concurrency(self) -> None:
        llm = _mock_llm(score=4)
        result = evaluate_turn(llm, _turn_item(), num_workers=2)
        assert len(result.scores) == 5

    def test_metrics_use_full_conversation_history(self) -> None:
        """Metrics should receive the full conversation history, not just the current turn."""
        history = [
            ChatMessage(role="user", content="previous question"),
            ChatMessage(role="assistant", content="previous answer"),
            ChatMessage(role="user", content="follow-up question"),
            ChatMessage(role="assistant", content="follow-up answer"),
        ]
        current_turn = [
            ChatMessage(role="user", content="follow-up question"),
            ChatMessage(role="assistant", content="follow-up answer"),
        ]
        turn_item = TurnItem(
            chat_id="c1",
            turn_id=1,
            current_turn=current_turn,
            conversation_history=history,
            system_prompt="sys",
            knowledge=["k1"],
            profile="profile",
            user_goal="goal",
        )

        llm = _mock_llm(score=4)
        evaluate_turn(llm, turn_item, metrics_to_run=["helpfulness"])

        call_args = llm.call.call_args_list[0]
        messages_sent = call_args[0][0]
        user_prompt = next(m["content"] for m in messages_sent if m["role"] == "user")

        assert "previous question" in user_prompt
        assert "previous answer" in user_prompt

    def test_custom_qual_metadata_is_preserved(self) -> None:
        class StubQual(QualitativeMetric):
            def __init__(self) -> None:
                super().__init__(name="stub_qual")

            def evaluate(self, score_input: ScoreInput) -> QualResult:
                return QualResult(
                    name=self.name,
                    value="flagged",
                    reason="captured metadata",
                    metadata={"source": "custom-turn-metric", "severity": "high"},
                )

        llm = _mock_llm(score=4)
        result = evaluate_turn(
            llm,
            _turn_item(),
            custom_qualitative_metrics=[StubQual()],
        )

        qual = next(q for q in result.qual_scores if q.name == "stub_qual")
        assert qual.value == "flagged"
        assert qual.metadata == {
            "source": "custom-turn-metric",
            "severity": "high",
        }

    def test_custom_quant_metadata_is_preserved(self) -> None:
        class StubQuant(QuantitativeMetric):
            def __init__(self) -> None:
                super().__init__(name="stub_quant")

            def score(self, score_input: ScoreInput) -> QuantResult:
                return QuantResult(
                    name=self.name,
                    value=4.5,
                    reason="captured metadata",
                    metadata={"source": "custom-turn-metric", "band": "strong"},
                )

        llm = _mock_llm(score=4)
        result = evaluate_turn(
            llm,
            _turn_item(),
            custom_metrics=[StubQuant()],
        )

        score = next(s for s in result.scores if s.name == "stub_quant")
        assert score.value == 4.5
        assert score.metadata == {
            "source": "custom-turn-metric",
            "band": "strong",
        }

    def test_usage_tracking_context_propagates_to_metric_threads(self) -> None:
        class UsageTrackingMetric(QuantitativeMetric):
            def __init__(self) -> None:
                super().__init__(name="usage_tracking_metric")

            def score(self, score_input: ScoreInput) -> QuantResult:
                track_usage("gpt-4o", "openai", 7, 2)
                return QuantResult(name=self.name, value=4.0, reason="tracked")

        llm = _mock_llm(score=4)
        with usage_run() as tracker, usage_tags(component="threaded_metric"):
            evaluate_turn(
                llm,
                _turn_item(),
                custom_metrics=[UsageTrackingMetric()],
                metrics_to_run=["nonexistent"],
                num_workers=2,
            )

        assert len(tracker.records) == 1
        assert tracker.records[0].component == "threaded_metric"
        assert tracker.records[0].input_tokens == 7
        assert tracker.records[0].output_tokens == 2

    def test_behavior_failure_filters_use_agent_metrics_enum(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        renamed_agent = "renamed_agent_behavior_failure"
        renamed_tool = "renamed_tool_call_behavior_failure"
        renamed_enum = SimpleNamespace(
            **{
                member.name: (
                    SimpleNamespace(value=renamed_agent)
                    if member is AgentMetrics.AGENT_BEHAVIOR_FAILURE
                    else SimpleNamespace(value=renamed_tool)
                    if member is AgentMetrics.TOOL_CALL_BEHAVIOR_FAILURE
                    else member
                )
                for member in AgentMetrics
            }
        )
        monkeypatch.setattr(evaluate_module, "AgentMetrics", renamed_enum)

        msgs = [
            ChatMessage(role="user", content="hi"),
            ChatMessage(role="assistant", content="hello"),
        ]
        turn_with_tool = TurnItem(
            chat_id="c1",
            turn_id=0,
            current_turn=msgs,
            conversation_history=msgs,
            system_prompt="sys",
            knowledge=["k1"],
            profile="profile",
            user_goal="goal",
            tool_calls=[ToolCall(id="tc-1", name="lookup", arguments={})],
        )

        llm = _mock_llm()
        res_agent_renamed = evaluate_turn(
            llm, turn_with_tool, metrics_to_run=[renamed_agent]
        )
        assert res_agent_renamed.turn_behavior_failure == "no failure"
        assert res_agent_renamed.qual_scores == []

        res_agent_old = evaluate_turn(
            llm, turn_with_tool, metrics_to_run=["agent_behavior_failure"]
        )
        assert (
            res_agent_old.turn_behavior_failure
            == EvaluationOutcomes.SKIPPED_GOOD_PERFORMANCE.value
        )

        res_tool_renamed = evaluate_turn(
            llm, turn_with_tool, metrics_to_run=[renamed_tool]
        )
        assert len(res_tool_renamed.qual_scores) == 1
        assert res_tool_renamed.qual_scores[0].name == renamed_agent

        res_tool_old = evaluate_turn(
            llm, turn_with_tool, metrics_to_run=["tool_call_behavior_failure"]
        )
        assert res_tool_old.qual_scores == []
