# SPDX-License-Identifier: Apache-2.0
"""Tests for Evaluator.evaluate(), save_results(), display_evaluation_summary()."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from arksim.evaluator import evaluator as evaluator_module
from arksim.evaluator.entities import EvaluationParams
from arksim.evaluator.evaluator import Evaluator
from arksim.evaluator.utils.enums import AgentMetrics
from arksim.evaluator.utils.schema import QualSchema, ScoreSchema, UniqueErrorsSchema
from arksim.scenario import Scenario, Scenarios
from arksim.scenario.entities import ExpectedToolCall, ToolCallsAssertion
from arksim.simulation_engine import SIMULATION_SCHEMA_VERSION
from arksim.simulation_engine.entities import (
    Conversation,
    Message,
    SimulatedUserPrompt,
    Simulation,
)


def _mock_llm() -> MagicMock:
    """LLM that returns score 4 for quant metrics and empty unique errors."""
    llm = MagicMock()

    def _call_side_effect(
        messages: list, schema: type | None = None, **kw: object
    ) -> object:
        if schema is UniqueErrorsSchema:
            return UniqueErrorsSchema(unique_errors=[])
        if schema is not None and hasattr(schema, "model_fields"):
            if "label" in schema.model_fields:
                return QualSchema(label="no failure", reason="fine")
            return ScoreSchema(score=4, reason="good")
        return "text response"

    llm.call.side_effect = _call_side_effect
    return llm


def _simulation() -> Simulation:
    return Simulation(
        schema_version=SIMULATION_SCHEMA_VERSION,
        simulator_version="v1",
        simulation_id="sim-1",
        conversations=[
            Conversation(
                conversation_id="conv-1",
                scenario_id="sc-1",
                conversation_history=[
                    Message(turn_id=0, role="simulated_user", content="Hi"),
                    Message(turn_id=0, role="assistant", content="Hello!"),
                ],
                simulated_user_prompt=SimulatedUserPrompt(
                    simulated_user_prompt_template="tmpl",
                    variables={
                        "scenario.goal": "help",
                        "scenario.knowledge": [],
                    },
                ),
            )
        ],
    )


class TestEvaluatorEvaluate:
    def test_evaluate_returns_evaluation(self) -> None:
        llm = _mock_llm()
        params = EvaluationParams(output_dir="/tmp/eval_test", num_workers=1)
        ev = Evaluator(params=params, llm=llm)
        result = ev.evaluate(_simulation())
        assert result is not None
        assert len(result.conversations) == 1
        assert result.simulation_id == "sim-1"
        assert ev.total_conversations == 1
        assert ev.total_turns >= 1

    def test_evaluate_auto_workers(self) -> None:
        llm = _mock_llm()
        params = EvaluationParams(output_dir="/tmp/eval_test", num_workers="auto")
        ev = Evaluator(params=params, llm=llm)
        result = ev.evaluate(_simulation())
        assert len(result.conversations) == 1

    def test_trajectory_matching_respects_metrics_to_run(self) -> None:
        scenarios = Scenarios(
            schema_version="v2",
            scenarios=[
                Scenario(
                    scenario_id="sc-1",
                    user_id="u1",
                    goal="cancel order",
                    agent_context="ctx",
                    user_profile="profile",
                    assertions=[
                        ToolCallsAssertion(
                            type="tool_calls",
                            expected=[ExpectedToolCall(name="cancel_order")],
                            match_mode="contains",
                        )
                    ],
                )
            ],
        )
        llm = _mock_llm()

        ev_run = Evaluator(
            params=EvaluationParams(
                output_dir="/tmp/eval_test",
                num_workers=1,
                metrics_to_run=[AgentMetrics.TOOL_CALL_BEHAVIOR_FAILURE.value],
            ),
            llm=llm,
            scenarios=scenarios,
        )
        result_run = ev_run.evaluate(_simulation())
        run_quals = result_run.conversations[0].turn_scores[0].qual_scores
        assert any("[Trajectory]" in q.reason for q in run_quals)

        ev_skip = Evaluator(
            params=EvaluationParams(
                output_dir="/tmp/eval_test",
                num_workers=1,
                metrics_to_run=[AgentMetrics.HELPFULNESS.value],
            ),
            llm=llm,
            scenarios=scenarios,
        )
        result_skip = ev_skip.evaluate(_simulation())
        skip_quals = result_skip.conversations[0].turn_scores[0].qual_scores
        assert not any("[Trajectory]" in q.reason for q in skip_quals)

    def test_trajectory_matching_uses_agent_metrics_enum(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        scenarios = Scenarios(
            schema_version="v2",
            scenarios=[
                Scenario(
                    scenario_id="sc-1",
                    user_id="u1",
                    goal="cancel order",
                    agent_context="ctx",
                    user_profile="profile",
                    assertions=[
                        ToolCallsAssertion(
                            type="tool_calls",
                            expected=[ExpectedToolCall(name="cancel_order")],
                            match_mode="contains",
                        )
                    ],
                )
            ],
        )
        renamed_value = "renamed_tool_call_behavior_failure"
        renamed_enum = SimpleNamespace(
            **{
                member.name: (
                    SimpleNamespace(value=renamed_value)
                    if member is AgentMetrics.TOOL_CALL_BEHAVIOR_FAILURE
                    else member
                )
                for member in AgentMetrics
            }
        )
        monkeypatch.setattr(evaluator_module, "AgentMetrics", renamed_enum)
        llm = _mock_llm()

        ev_renamed = Evaluator(
            params=EvaluationParams(
                output_dir="/tmp/eval_test",
                num_workers=1,
                metrics_to_run=[renamed_value],
            ),
            llm=llm,
            scenarios=scenarios,
        )
        result_renamed = ev_renamed.evaluate(_simulation())
        renamed_quals = result_renamed.conversations[0].turn_scores[0].qual_scores
        assert any("[Trajectory]" in q.reason for q in renamed_quals)

        ev_old = Evaluator(
            params=EvaluationParams(
                output_dir="/tmp/eval_test",
                num_workers=1,
                metrics_to_run=["tool_call_behavior_failure"],
            ),
            llm=llm,
            scenarios=scenarios,
        )
        result_old = ev_old.evaluate(_simulation())
        old_quals = result_old.conversations[0].turn_scores[0].qual_scores
        assert not any("[Trajectory]" in q.reason for q in old_quals)


class TestEvaluatorSaveResults:
    def test_save_raises_without_evaluate(self) -> None:
        params = EvaluationParams(output_dir="/tmp/eval_test", num_workers=1)
        ev = Evaluator(params=params, llm=None)
        with pytest.raises(ValueError, match="No evaluation results"):
            ev.save_results()

    def test_save_after_evaluate(self, temp_dir: str) -> None:
        llm = _mock_llm()
        params = EvaluationParams(output_dir=temp_dir, num_workers=1)
        ev = Evaluator(params=params, llm=llm)
        ev.evaluate(_simulation())
        ev.save_results()
        assert os.path.exists(os.path.join(temp_dir, "evaluation.json"))


class TestDisplayEvaluationSummary:
    def test_display_without_results(self) -> None:
        params = EvaluationParams(output_dir="/tmp/eval_test", num_workers=1)
        ev = Evaluator(params=params, llm=None)
        ev.total_conversations = 0
        ev.total_turns = 0
        ev.display_evaluation_summary()  # should not crash

    def test_display_with_results(self) -> None:
        llm = _mock_llm()
        params = EvaluationParams(output_dir="/tmp/eval_test", num_workers=1)
        ev = Evaluator(params=params, llm=llm)
        ev.evaluate(_simulation())
        ev.display_evaluation_summary()  # should not crash

    def test_display_summary_uses_agent_metrics_enum(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        renamed_value = "renamed_helpfulness"
        renamed_enum = SimpleNamespace(
            **{
                member.name: (
                    SimpleNamespace(value=renamed_value)
                    if member is AgentMetrics.HELPFULNESS
                    else member
                )
                for member in AgentMetrics
            }
        )
        monkeypatch.setattr(evaluator_module, "AgentMetrics", renamed_enum)

        llm = _mock_llm()
        params = EvaluationParams(
            output_dir="/tmp/eval_test",
            num_workers=1,
            metrics_to_run=[AgentMetrics.HELPFULNESS.value],
        )
        ev = Evaluator(params=params, llm=llm)
        ev.evaluate(_simulation())

        with caplog.at_level("INFO"):
            ev.display_evaluation_summary()

        assert "Overall Average:" not in caplog.text

        assert ev.evaluation_results is not None
        ev.evaluation_results.conversations[0].turn_scores[0].scores[
            0
        ].name = renamed_value
        caplog.clear()
        with caplog.at_level("INFO"):
            ev.display_evaluation_summary()

        assert "Overall Average:" in caplog.text
