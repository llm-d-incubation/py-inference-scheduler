# Copyright 2026 llm-d
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from collections import Counter

from py_inference_scheduler.framework import (
    CycleState,
    Endpoint,
    LLMRequest,
    SchedulerProfile,
    ScoredEndpoint,
    WeightedScorer,
)
from py_inference_scheduler.plugins import (
    KVCacheScorer,
    MaxScorePicker,
    RunningQueueScorer,
    WaitingQueueScorer,
)


def _scored(*pairs: tuple[str, float]) -> list[ScoredEndpoint]:
    return [ScoredEndpoint(endpoint=Endpoint(name=n), score=s) for n, s in pairs]


def _pick(picker: MaxScorePicker, scored: list[ScoredEndpoint]) -> str:
    picked = picker.pick(CycleState(), LLMRequest(request_id="r"), scored)
    assert picked is not None
    return picked.endpoint.name


def test_empty_returns_none():
    assert MaxScorePicker().pick(CycleState(), LLMRequest(request_id="r"), []) is None


def test_single_top_score_always_wins():
    picker = MaxScorePicker()
    scored = _scored(("b", 0.9), ("c", 0.5), ("a", 0.2))
    assert {_pick(picker, scored) for _ in range(5)} == {"b"}


def test_tied_top_scores_take_turns():
    picker = MaxScorePicker()
    scored = _scored(("a", 1.0), ("b", 1.0), ("c", 1.0), ("d", 0.1))
    picks = [_pick(picker, scored) for _ in range(6)]
    assert picks == ["a", "b", "c", "a", "b", "c"]


def test_turns_do_not_depend_on_candidate_order():
    picker = MaxScorePicker()
    first = _pick(picker, _scored(("b", 1.0), ("a", 1.0)))
    second = _pick(picker, _scored(("a", 1.0), ("b", 1.0)))
    assert {first, second} == {"a", "b"}


def test_idle_fleet_spreads_requests_across_replicas():
    # With the default backpressure profile, idle replicas all score the same.
    # Every request used to land on the first candidate until metrics moved.
    profile = SchedulerProfile(
        name="epp_backpressure",
        scorers=[
            WeightedScorer(WaitingQueueScorer(), 1.0),
            WeightedScorer(RunningQueueScorer(), 1.0),
            WeightedScorer(KVCacheScorer(), 2.0),
        ],
        picker=MaxScorePicker(),
    )
    idle = {"num_waiting_reqs": 0, "num_running_reqs": 0, "kv": 0.0}
    candidates = [Endpoint(name=f"r{i}", attributes={"routing_stats": idle}) for i in range(4)]

    counts: Counter[str] = Counter()
    for i in range(8):
        result = profile.run(LLMRequest(request_id=str(i)), CycleState(), candidates)
        counts[result.endpoint_list[0].endpoint.name] += 1

    assert counts == {"r0": 2, "r1": 2, "r2": 2, "r3": 2}
