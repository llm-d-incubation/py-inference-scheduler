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

import pytest

from py_inference_scheduler import Scheduler
from py_inference_scheduler.core.config import SchedulerConfig
from py_inference_scheduler.framework import CycleState, Endpoint, LLMRequest, build_scorer
from py_inference_scheduler.plugins import StickySessionScorer

_HEADER_NAME = "x-sticky-session"


def _pods(*names: str) -> dict[str, Endpoint]:
    return {name: Endpoint(name=name) for name in names}


def _ep(name: str, *, kv: float = 0.0, wait: int = 0, q: int = 0) -> Endpoint:
    return Endpoint(
        name=name,
        attributes={"queue_len": q, "routing_stats": {"kv": kv, "num_waiting_reqs": wait}},
    )


def _request(value: str | None, *, prompt_tokens: int = 0) -> LLMRequest:
    headers = {} if value is None else {_HEADER_NAME: value}
    body = [1] * prompt_tokens if prompt_tokens > 0 else None
    return LLMRequest(request_id="request-1", body=body, headers=headers)


def _selected(scores: dict[str, float]) -> str:
    selected = [name for name, score in scores.items() if score == 1.0]
    assert len(selected) == 1
    return selected[0]


def test_sticky_session_requires_header_name():
    with pytest.raises(ValueError, match="header name"):
        StickySessionScorer(header_name="")


def test_sticky_session_rejects_invalid_params():
    with pytest.raises(ValueError, match="mode"):
        StickySessionScorer(header_name=_HEADER_NAME, mode="invalid")
    with pytest.raises(ValueError, match="max_sessions"):
        StickySessionScorer(header_name=_HEADER_NAME, max_sessions=0)
    with pytest.raises(ValueError, match="spillover_max_prompt_tokens"):
        StickySessionScorer(header_name=_HEADER_NAME, spillover_max_prompt_tokens=-1)


def test_sticky_session_scores_empty_candidates():
    scorer = StickySessionScorer(header_name=_HEADER_NAME)

    assert scorer.score(CycleState(), _request("tenant-a"), {}) == {}


def test_sticky_session_missing_or_empty_header_returns_zero_scores():
    scorer = StickySessionScorer(header_name=_HEADER_NAME)
    pods = _pods("ep1", "ep2")

    assert scorer.score(CycleState(), _request(None), pods) == {"ep1": 0.0, "ep2": 0.0}
    assert scorer.score(CycleState(), _request("   "), pods) == {"ep1": 0.0, "ep2": 0.0}


def test_sticky_session_stateful_abstains_on_turn1_and_pins_via_pre_request():
    scorer = StickySessionScorer(header_name="X-Sticky-Session")
    pods = _pods("ep1", "ep2", "ep3")
    req_lower = LLMRequest(request_id="r1", headers={_HEADER_NAME: "tenant/a:chat#42"})
    req_mixed = LLMRequest(request_id="r2", headers={"X-Sticky-Session": "tenant/a:chat#42"})

    # Turn 1 (unseen): abstains so companion load scorers choose the best replica.
    assert scorer.score(CycleState(), req_lower, pods) == {"ep1": 0.0, "ep2": 0.0, "ep3": 0.0}

    # Record placement on ep2; subsequent turns pin to ep2 (case-insensitive header).
    scorer.pre_request(CycleState(), req_lower, pods["ep2"])
    assert scorer.score(CycleState(), req_mixed, pods) == {"ep1": 0.0, "ep2": 1.0, "ep3": 0.0}

    # If ep2 is removed from candidates, abstains again so companion scorers re-place cleanly.
    remaining = {k: v for k, v in pods.items() if k != "ep2"}
    assert scorer.score(CycleState(), req_mixed, remaining) == {"ep1": 0.0, "ep3": 0.0}


def test_sticky_session_stateful_evicts_lru_beyond_max_sessions():
    scorer = StickySessionScorer(header_name=_HEADER_NAME, max_sessions=2)
    pods = _pods("ep1", "ep2")

    scorer.pre_request(CycleState(), _request("s1"), pods["ep1"])
    scorer.pre_request(CycleState(), _request("s2"), pods["ep2"])
    # Refresh s1 so s2 is LRU; adding s3 evicts s2.
    scorer.pre_request(CycleState(), _request("s1"), pods["ep1"])
    scorer.pre_request(CycleState(), _request("s3"), pods["ep1"])

    assert scorer.score(CycleState(), _request("s1"), pods) == {"ep1": 1.0, "ep2": 0.0}
    assert scorer.score(CycleState(), _request("s2"), pods) == {"ep1": 0.0, "ep2": 0.0}
    assert scorer.score(CycleState(), _request("s3"), pods) == {"ep1": 1.0, "ep2": 0.0}


def test_sticky_session_stateful_turn1_kv_placement_and_early_spillover():
    cfg = SchedulerConfig.from_dict(
        {
            "profile_handler": {"type": "single_profile"},
            "profiles": {
                "p": {
                    "scorers": [
                        {
                            "type": "sticky_session",
                            "weight": 10.0,
                            "header_name": _HEADER_NAME,
                            "spillover_max_prompt_tokens": 3000,
                            "spillover_kv_threshold": 0.92,
                            "spillover_waiting_threshold": 12,
                            "spillover_target_kv_max": 0.65,
                        },
                        {"type": "kv_cache", "weight": 0.50},
                        {"type": "waiting_queue", "weight": 0.30},
                        {"type": "least_queue", "weight": 0.20},
                    ],
                    "picker": {"type": "max_score"},
                }
            },
        }
    )
    sched = Scheduler.new_with_config(cfg)

    def _pick(prompt_tokens: int, candidates: list[Endpoint]) -> str:
        return str(
            sched.run(_request("s1", prompt_tokens=prompt_tokens), candidates=candidates)[
                0
            ].endpoint.name
        )

    # 1. Turn 1: unseen session lands on e1 (lowest KV=0.20 vs e0=0.85).
    eps = [_ep("e0", kv=0.85, wait=5, q=40), _ep("e1", kv=0.20, wait=0, q=10)]
    assert _pick(1000, eps) == "e1"

    # 2. Turn 2 (healthy home): stays pinned to e1 even when e0 is less loaded.
    eps_flip = [_ep("e0", kv=0.10, wait=0, q=5), _ep("e1", kv=0.70, wait=2, q=20)]
    assert _pick(2000, eps_flip) == "e1"

    # 3. Deep turn (> 3000 tokens) on saturated home e1: must NOT spill (protects deep prefix).
    eps_sat = [_ep("e0", kv=0.10, wait=0, q=5), _ep("e1", kv=0.98, wait=20, q=80)]
    assert _pick(6000, eps_sat) == "e1"

    # 4. Cheap early turn (<= 3000 tokens) when home e1 is saturated and e0 has headroom:
    # spills over to e0 and re-pins s1 to e0.
    eps_spill = [_ep("e0", kv=0.40, wait=0, q=10), _ep("e1", kv=0.95, wait=15, q=80)]
    assert _pick(2500, eps_spill) == "e0"

    # Subsequent deep turn stays pinned to new home e0.
    assert _pick(5000, eps_flip) == "e0"


def test_sticky_session_hash_mode_uses_case_insensitive_header_lookup():
    scorer = StickySessionScorer(header_name="X-Sticky-Session", mode="hash")
    pods = _pods("ep1", "ep2", "ep3")
    lower = LLMRequest(request_id="request-1", headers={_HEADER_NAME: "tenant-a"})
    mixed = LLMRequest(
        request_id="request-1",
        headers={"X-Sticky-Session": "tenant-a"},
    )

    lower_scores = scorer.score(CycleState(), lower, pods)
    mixed_scores = scorer.score(CycleState(), mixed, pods)

    assert lower_scores == mixed_scores
    assert set(lower_scores.values()) == {0.0, 1.0}


def test_sticky_session_hash_mode_remaps_only_when_winner_is_removed():
    scorer = StickySessionScorer(header_name=_HEADER_NAME, mode="hash")
    pods = _pods("ep1", "ep2", "ep3", "ep4")
    request = _request("tenant-a")

    original = _selected(scorer.score(CycleState(), request, pods))
    remaining = {name: endpoint for name, endpoint in pods.items() if name != original}
    remapped = _selected(scorer.score(CycleState(), request, remaining))
    restored = _selected(scorer.score(CycleState(), request, pods))

    assert remapped != original
    assert restored == original


def test_sticky_session_can_be_built_from_registry():
    scorer = build_scorer("sticky_session", header_name=_HEADER_NAME)

    assert isinstance(scorer, StickySessionScorer)
    assert scorer.mode == "stateful"
