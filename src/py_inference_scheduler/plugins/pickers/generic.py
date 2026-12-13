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

import random
import threading
from collections import OrderedDict
from typing import Sequence

from py_inference_scheduler.framework import (
    CycleState,
    LLMRequest,
    PickerPlugin,
    ScoredEndpoint,
    register_picker,
)


@register_picker("random")
class RandomPicker(PickerPlugin):
    def __init__(self, max_num: int = 1) -> None:
        self.max_num = max_num

    def pick(
        self,
        cycle_state: CycleState,
        request: LLMRequest,
        scored_endpoints: Sequence[ScoredEndpoint],
    ) -> ScoredEndpoint | None:
        if not scored_endpoints:
            return None
        top = scored_endpoints[: self.max_num]
        return random.choice(top)  # noqa: S311


# Caps the per-tie-set counters as endpoints come and go.
_MAX_TIE_COUNTERS = 1024


@register_picker("max_score")
class MaxScorePicker(PickerPlugin):
    """Picks the highest-scoring endpoint.

    Endpoints tied for the top score take turns: each tied set keeps its own
    counter, so equal endpoints share traffic instead of the first candidate
    taking every request. This matches the max-score picker in llm-d-router.
    """

    def __init__(self, max_num: int = 1) -> None:
        self.max_num = max_num
        self._tie_counters: OrderedDict[tuple[str, ...], int] = OrderedDict()
        self._lock = threading.Lock()

    def pick(
        self,
        cycle_state: CycleState,
        request: LLMRequest,
        scored_endpoints: Sequence[ScoredEndpoint],
    ) -> ScoredEndpoint | None:
        if not scored_endpoints:
            return None
        top = max(se.score for se in scored_endpoints)
        tied = sorted(
            (se for se in scored_endpoints if se.score == top),
            key=lambda se: se.endpoint.name,
        )
        if len(tied) == 1:
            return tied[0]
        return tied[self._next_turn(tuple(se.endpoint.name for se in tied)) % len(tied)]

    def _next_turn(self, key: tuple[str, ...]) -> int:
        with self._lock:
            turn = self._tie_counters.pop(key, 0)
            self._tie_counters[key] = turn + 1
            if len(self._tie_counters) > _MAX_TIE_COUNTERS:
                self._tie_counters.popitem(last=False)
            return turn
