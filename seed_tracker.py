"""Per-seed state tracking and scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, TYPE_CHECKING

from dabs.feature_extractor import SeedMeta

if TYPE_CHECKING:
    from dabs.function_seed_classifier import FunctionSeedClassifier

_SRC_RE = re.compile(r"src:(\d+)")

_PROXIMITY_WEIGHT = {
    "PROXIMAL":    2.0,
    "APPROACHING": 0.5,
    "DISTANT":     0.1,
    "EXHAUSTED":   0.0,
    "exploring":   0.5,
    "virgin":      0.2,
    "exploit":     0.05,
}

_OFFSPRING_FOR_APPROACHING = 3


@dataclass
class SeedState:
    state: str = "DISTANT"
    inject_count: int = 0
    offspring: int = 0
    directed_offspring: int = 0
    crash_offspring: int = 0
    last_fertile_round: int = -1


class SeedTracker:
    """Manages per-seed proximity states and crash-derived scoring signals."""

    def __init__(self, out_dir: str):
        self.out_dir  = Path(out_dir)
        self._states: Dict[int, SeedState] = {}
        self._crash_parents: Set[int]      = set()
        self._known_crash_files: Set[str]  = set()
        self._slow_seeds: Set[int]         = set()
        self._round: int                   = 0

    def update(
        self,
        seeds: List[SeedMeta],
        round_idx: int,
        classifier: Optional["FunctionSeedClassifier"] = None,
    ) -> None:
        """
        Rebuild offspring counts from the live queue.
        If a classifier is provided, count directed offspring (offspring that
        are classified as function seeds).
        """
        self._round = round_idx

        offspring_counts: Dict[int, int] = {}
        for s in seeds:
            for src_id in s.src_ids:
                offspring_counts[src_id] = offspring_counts.get(src_id, 0) + 1

        function_seed_ids: Set[int] = set()
        if classifier is not None:
            function_seed_ids = {s.seed_id for s in seeds if classifier.is_function_seed(s.seed_id)}

        for s in seeds:
            if s.seed_id not in self._states:
                self._states[s.seed_id] = SeedState()
            st = self._states[s.seed_id]

            new_count = offspring_counts.get(s.seed_id, 0)
            if new_count > st.offspring:
                st.offspring = new_count

            if classifier is not None:
                directed = sum(
                    1 for c in seeds
                    if s.seed_id in c.src_ids and c.seed_id in function_seed_ids
                )
                if directed > st.directed_offspring:
                    st.directed_offspring = directed
                    st.last_fertile_round = round_idx

            if st.state == "DISTANT":
                if s.seed_id in function_seed_ids:
                    st.state = "PROXIMAL"
                elif st.offspring >= _OFFSPRING_FOR_APPROACHING:
                    st.state = "APPROACHING"
            elif st.state == "APPROACHING":
                if s.seed_id in function_seed_ids:
                    st.state = "PROXIMAL"

    def update_crashes(self, seeds: List[SeedMeta]) -> int:
        """
        Scan ALL crash directories for new files.  Trace each crash's src:
        chain and mark ancestors as PROXIMAL.

        AFL archives crashes/ → crashes.TIMESTAMP/ on every -i- resume, so
        we scan crashes* to get the cumulative total across sessions.

        Returns the number of new crash files found since last call.
        """
        all_crash_files: Set[str] = set()
        for crash_dir in self.out_dir.glob("crashes*"):
            if crash_dir.is_dir():
                for f in crash_dir.iterdir():
                    if f.is_file() and f.name not in ("README.txt", ".gitkeep"):
                        all_crash_files.add(f.name)

        new_files = all_crash_files - self._known_crash_files
        self._known_crash_files |= all_crash_files

        if new_files and seeds:
            seed_by_id: Dict[int, SeedMeta] = {s.seed_id: s for s in seeds}
            for fname in new_files:
                m = _SRC_RE.search(fname)
                if m:
                    self._mark_ancestor(int(m.group(1)), seed_by_id, depth=0)

        return len(new_files)

    def update_function_seeds(
        self,
        classifier: "FunctionSeedClassifier",
        seeds: List[SeedMeta],
    ) -> None:
        """
        Promote seeds confirmed as function seeds by the classifier to PROXIMAL.
        Crash parents are always PROXIMAL regardless of classifier output.
        """
        for s in seeds:
            if s.seed_id not in self._states:
                self._states[s.seed_id] = SeedState()
            st = self._states[s.seed_id]

            if classifier.is_function_seed(s.seed_id):
                if st.state in ("DISTANT", "APPROACHING"):
                    st.state = "PROXIMAL"
            elif s.seed_id in self._crash_parents:
                st.state = "PROXIMAL"

    def score(self, seed: SeedMeta) -> float:
        """
        Proximity-based priority score.  Higher → seed deserves more energy.

          score = proximity_weight × (1 + directed_fertility) × crash_lineage_bonus

        EXHAUSTED seeds get 0; PROXIMAL seeds get maximum weight.
        Injected seeds are penalised on each re-injection to prevent cycling.
        """
        if seed.seed_id in self._slow_seeds:
            return 0.0

        st = self._states.get(seed.seed_id, SeedState())

        proximity_weight = _PROXIMITY_WEIGHT.get(st.state, 0.1)
        if proximity_weight == 0.0:
            return 0.0

        directed_fert = min(st.directed_offspring * 0.5, 10.0)
        total_fert = min(st.offspring * 0.1, 2.0)
        crash_bonus = 1.0
        if seed.seed_id in self._crash_parents:
            crash_bonus = 3.0 + st.crash_offspring * 0.5

        base = proximity_weight * (1.0 + directed_fert + total_fert) * crash_bonus

        if st.last_fertile_round >= 0:
            rounds_ago = self._round - st.last_fertile_round
            if rounds_ago < 5:
                base += max(0.0, 3.0 - rounds_ago * 0.6)

        if seed.has_cov:
            base += 1.0

        if st.inject_count > 0:
            base *= max(0.1, 1.0 - st.inject_count * 0.1)

        return base

    def mark_injected(self, seed_id: int) -> None:
        """Record that DABS is promoting this seed in the current round."""
        if seed_id not in self._states:
            self._states[seed_id] = SeedState()
        st = self._states[seed_id]
        st.inject_count += 1

        if (st.state not in ("PROXIMAL", "EXHAUSTED")
                and st.inject_count >= 5
                and st.directed_offspring == 0
                and st.crash_offspring == 0):
            st.state = "EXHAUSTED"

    def crash_count(self) -> int:
        """Cumulative crash count across all sessions (monotonically non-decreasing)."""
        return len(self._known_crash_files)

    @property
    def crash_parent_count(self) -> int:
        return len(self._crash_parents)

    def mark_slow(self, seed_id: int) -> None:
        """Permanently blacklist a seed that caused an AFL calibration timeout."""
        self._slow_seeds.add(seed_id)

    def is_slow(self, seed_id: int) -> bool:
        return seed_id in self._slow_seeds

    def is_crash_parent(self, seed_id: int) -> bool:
        return seed_id in self._crash_parents

    def get_state(self, seed_id: int) -> str:
        return self._states.get(seed_id, SeedState()).state

    def _mark_ancestor(
        self,
        seed_id: int,
        seed_by_id: Dict[int, SeedMeta],
        depth: int,
    ) -> None:
        """Recursively mark src: ancestors of a crash seed as PROXIMAL (max depth 6)."""
        if seed_id in self._crash_parents or depth > 6:
            return
        self._crash_parents.add(seed_id)

        if seed_id not in self._states:
            self._states[seed_id] = SeedState()
        st = self._states[seed_id]
        st.crash_offspring += 1
        st.state = "PROXIMAL"

        parent = seed_by_id.get(seed_id)
        if parent:
            for gp_id in parent.src_ids:
                self._mark_ancestor(gp_id, seed_by_id, depth + 1)
