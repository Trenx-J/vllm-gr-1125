# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""A ranking step without ``gr_params`` must not reach the native sampler.

vLLM sends synthetic requests at start-up (the KV cache sizing warmup) that
carry no ``gr_params``. A ranking model returns candidate scores, not
vocab-sized logits, so the native sampler's logprob gathers would run out of
bounds. The ranking hook consumes such a step and returns an output without
scores instead.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.v1.worker import ranking_common, ranking_v2

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _runner(*, async_scheduling: bool = False, with_state: bool = True):
    input_batch = SimpleNamespace(req_ids=["warmup-0", "warmup-1"])
    state = SimpleNamespace(hidden_states=torch.zeros(4, 1), input_batch=input_batch)
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(async_scheduling=async_scheduling)
        ),
        execute_model_state=state if with_state else None,
    )
    return runner, input_batch


@pytest.fixture
def ranking_model(monkeypatch):
    monkeypatch.setattr(ranking_v2, "ranking_gr_model", lambda _config: True)


def test_step_without_ranking_batch_returns_output_without_scores(ranking_model):
    # GIVEN a ranking model whose step carries no gr_params (a synthetic warmup step)
    runner, _ = _runner()

    # WHEN the ranking hook builds the step output
    output = ranking_v2.maybe_return_ranking_output_v2(runner)

    # THEN it returns an output for the step's requests with no scores and no tokens
    assert output.req_ids == ["warmup-0", "warmup-1"]
    assert output.prompt_logprobs_dict == {}
    assert output.sampled_token_ids is None


def test_step_without_ranking_batch_consumes_the_runner_state(ranking_model):
    # GIVEN a synthetic step whose forward pass left its state on the runner
    runner, _ = _runner()

    # WHEN the ranking hook builds the step output
    ranking_v2.maybe_return_ranking_output_v2(runner)

    # THEN the state is consumed, as the native sampler would, so the next step starts clean
    assert runner.execute_model_state is None


def test_async_scheduling_wraps_the_empty_output(ranking_model):
    # GIVEN async scheduling and a synthetic step without gr_params
    runner, _ = _runner(async_scheduling=True)
    calls = []

    def factory(owner, output, prompt_logprobs):
        calls.append((owner, output, prompt_logprobs))
        return "async-output"

    # WHEN the ranking hook builds the step output
    result = ranking_v2.maybe_return_ranking_output_v2(runner, async_output_factory=factory)

    # THEN the platform factory wraps the empty scores
    assert result == "async-output"
    assert calls[0][2] == {}


def test_explicit_inputs_without_ranking_batch_still_defer(ranking_model):
    # GIVEN a caller (for example the Ascend runner) that passes its own batch without ranking facts
    runner, input_batch = _runner()

    # WHEN the ranking hook is asked to build output from those inputs
    result = ranking_v2.maybe_return_ranking_output_v2(runner, torch.zeros(4, 1), input_batch)

    # THEN it declines, as before, and leaves the runner state alone
    assert result is None
    assert runner.execute_model_state is not None


def test_non_ranking_model_is_left_to_the_native_sampler(monkeypatch):
    # GIVEN a model that does not use the ranking lifecycle
    monkeypatch.setattr(ranking_v2, "ranking_gr_model", lambda _config: False)
    runner, _ = _runner()

    # WHEN the ranking hook runs
    result = ranking_v2.maybe_return_ranking_output_v2(runner)

    # THEN it declines and leaves the state for the native sampler
    assert result is None
    assert runner.execute_model_state is not None


def test_step_with_ranking_batch_still_returns_candidate_scores(ranking_model):
    # GIVEN a step whose requests carry a ranking batch for two candidates
    runner, input_batch = _runner(with_state=False)
    input_batch.req_ids = ["r0"]
    input_batch.input_ids = torch.tensor([11, 22, 33, 44])
    input_batch.ranking_batch = ranking_common.RankingBatch(
        candidate_num=(2,), uids=(7,), candidate_ranges=((2, 4),)
    )
    hidden_states = torch.tensor([[0.0], [0.0], [0.25], [0.75]])

    # WHEN the ranking hook builds the step output
    output = ranking_v2.maybe_return_ranking_output_v2(runner, hidden_states, input_batch)

    # THEN the two trailing candidates are scored
    assert list(output.prompt_logprobs_dict) == ["r0"]
