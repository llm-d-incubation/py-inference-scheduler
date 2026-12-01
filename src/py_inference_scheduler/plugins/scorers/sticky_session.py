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

import hashlib
from collections import OrderedDict
from typing import Mapping

from py_inference_scheduler.framework import (
    CycleState,
    Endpoint,
    LLMRequest,
    ScorerPlugin,
    register_scorer,
)
from py_inference_scheduler.framework.helpers import prefill_tokens


@register_scorer("sticky_session")
class StickySessionScorer(ScorerPlugin):
    """Multi-turn sticky-session scorer.

    In stateful mode (default), unseen sessions abstain (0.0 for all replicas) so companion load
    scorers place Turn 1 on the least-loaded replica. pre_request records that placement and pins
    later turns to it (1.0), with an optional early-turn spillover escape hatch when the home
    replica saturates and the prompt is still cheap to re-prefill.

    In hash mode, stateless rendezvous hashing picks one replica per session for multi-replica
    routers that do not share session state.
    """

    def __init__(  # noqa: PLR0913
        self,
        header_name: str,
        *,
        mode: str = "stateful",
        max_sessions: int = 65536,
        spillover_max_prompt_tokens: int = 0,
        spillover_kv_threshold: float = 0.92,
        spillover_waiting_threshold: int = 12,
        spillover_target_kv_max: float = 0.65,
    ) -> None:
        if not header_name.strip():
            raise ValueError("Sticky session header name must be non-empty.")
        if mode not in {"stateful", "hash"}:
            raise ValueError(f"Sticky session mode must be 'stateful' or 'hash', got {mode!r}.")
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive.")
        if spillover_max_prompt_tokens < 0:
            raise ValueError("spillover_max_prompt_tokens must be >= 0.")
        self.header_name = header_name.strip().lower()
        self.mode = mode
        self.max_sessions = int(max_sessions)
        self.spillover_max_prompt_tokens = int(spillover_max_prompt_tokens)
        self.spillover_kv_threshold = float(spillover_kv_threshold)
        self.spillover_waiting_threshold = int(spillover_waiting_threshold)
        self.spillover_target_kv_max = float(spillover_target_kv_max)
        self._sessions: OrderedDict[str, str] = OrderedDict()

    def score(
        self,
        cycle_state: CycleState,
        request: LLMRequest,
        pods: Mapping[str, Endpoint],
    ) -> dict[str, float]:
        if not pods:
            return {}

        session_id = _session_id_from_headers(request.headers, self.header_name)
        if session_id is None:
            return dict.fromkeys(pods.keys(), 0.0)

        if self.mode == "hash":
            selected_name = max(
                pods,
                key=lambda name: _rendezvous_score(
                    session_id=session_id,
                    endpoint_name=name,
                ),
            )
            scores = dict.fromkeys(pods.keys(), 0.0)
            scores[selected_name] = 1.0
            return scores

        pinned = self._sessions.get(session_id)
        if pinned is None or pinned not in pods:
            # Abstain on unseen sessions or removed replicas so load scorers pick the home replica.
            return dict.fromkeys(pods.keys(), 0.0)
        if self._should_spill(request, pods[pinned], pods):
            return dict.fromkeys(pods.keys(), 0.0)
        scores = dict.fromkeys(pods.keys(), 0.0)
        scores[pinned] = 1.0
        return scores

    def pre_request(self, cycle_state: CycleState, request: LLMRequest, endpoint: Endpoint) -> None:
        if self.mode != "stateful":
            return
        session_id = _session_id_from_headers(request.headers, self.header_name)
        if session_id is None:
            return
        self._sessions[session_id] = endpoint.name
        self._sessions.move_to_end(session_id)
        if len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def _should_spill(
        self, request: LLMRequest, home: Endpoint, pods: Mapping[str, Endpoint]
    ) -> bool:
        if self.spillover_max_prompt_tokens <= 0 or len(pods) <= 1:
            return False
        if prefill_tokens(request.body) > self.spillover_max_prompt_tokens:
            return False
        home_kv, home_waiting = _kv_and_waiting(home)
        if (
            home_kv < self.spillover_kv_threshold
            and home_waiting < self.spillover_waiting_threshold
        ):
            return False
        for name, candidate in pods.items():
            if name == home.name:
                continue
            candidate_kv, candidate_waiting = _kv_and_waiting(candidate)
            if (
                candidate_kv <= self.spillover_target_kv_max
                and candidate_waiting < self.spillover_waiting_threshold
            ):
                return True
        return False


def _kv_and_waiting(endpoint: Endpoint) -> tuple[float, int]:
    routing_stats = endpoint.attributes.get("routing_stats")
    if not isinstance(routing_stats, dict):
        return 0.0, 0
    return (
        float(routing_stats.get("kv", 0.0) or 0.0),
        int(routing_stats.get("num_waiting_reqs", 0) or 0),
    )


def _session_id_from_headers(
    headers: dict[str, str],
    header_name: str,
) -> str | None:
    raw = next(
        (value for key, value in headers.items() if key.lower() == header_name),
        None,
    )
    if raw is None:
        return None
    session_id = raw.strip()
    return session_id or None


def _rendezvous_score(
    *,
    session_id: str,
    endpoint_name: str,
) -> int:
    key = f"{session_id}\0{endpoint_name}".encode()
    return int.from_bytes(hashlib.sha256(key).digest(), "big")
