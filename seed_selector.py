"""Seed selection strategies for AFLGo queue injection."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

from dabs.feature_extractor import SeedMeta, parse_queue_meta
from dabs.linucb_agent import ACTION_NAMES

if TYPE_CHECKING:
    from dabs.seed_tracker import SeedTracker
    from dabs.function_seed_classifier import FunctionSeedClassifier


def select_seeds(
    out_dir: str,
    action: int,
    n: int = 30,
    distance_file: str = "",
    tracker: Optional["SeedTracker"] = None,
    classifier: Optional["FunctionSeedClassifier"] = None,
    phase: int = 0,
    amplify_copies: int = 3,
    exploit_sec: int = 0,
    elapsed_sec: float = 0.0,
) -> List[str]:
    """
    Returns up to `n` absolute seed paths (possibly with duplicates for
    AMPLIFY_FUNCTION) selected according to `action`.

    Duplicates in the returned list cause the runner to write multiple copies
    of the same seed into the queue directory, amplifying AFL's energy budget
    for that seed.
    """
    action_name = ACTION_NAMES[action]
    seeds       = parse_queue_meta(out_dir)
    queue_dir   = Path(out_dir) / "queue"

    if not seeds:
        return []

    if action_name == "EXPLOIT_DISTANCE":
        selected = _exploit_distance(seeds, n, tracker)
    elif action_name == "EXPLOIT_RECENT":
        selected = _exploit_recent(seeds, n, tracker)
    elif action_name == "CRASH_NEIGHBOR":
        selected = _crash_neighbor(seeds, n, tracker)
    elif action_name == "AMPLIFY_FUNCTION":
        selected = _amplify_function(seeds, n, tracker, classifier, amplify_copies)
    elif action_name == "DIVERSIFY":
        selected = _diversify(seeds, n, tracker)
    elif action_name == "EXPLORE":
        selected = _explore(seeds, n, tracker)
    else:
        selected = _neutral(seeds, n, tracker)

    if tracker is not None:
        seen: set = set()
        for s in selected:
            if s.seed_id not in seen:
                tracker.mark_injected(s.seed_id)
                seen.add(s.seed_id)

    return [str(queue_dir / s.raw_name) for s in selected]

def _score(s: SeedMeta, tracker: Optional["SeedTracker"]) -> float:
    if tracker is None:
        return 1.0
    return tracker.score(s)


def _exploit_distance(
    seeds: List[SeedMeta],
    n: int,
    tracker: Optional["SeedTracker"],
) -> List[SeedMeta]:
    """Seeds ranked by directed proximity score."""
    scored = sorted(seeds, key=lambda s: _score(s, tracker), reverse=True)
    return scored[:n]


def _exploit_recent(
    seeds: List[SeedMeta],
    n: int,
    tracker: Optional["SeedTracker"],
) -> List[SeedMeta]:
    """
    Recency × directed fertility: prefer recently discovered seeds that
    are also PROXIMAL (high tracker score).
    """
    max_id = max(s.seed_id for s in seeds) if seeds else 1

    def key(s: SeedMeta) -> float:
        recency = s.seed_id / max_id
        score   = _score(s, tracker)
        return recency * 0.4 + score * 0.6

    return sorted(seeds, key=key, reverse=True)[:n]


def _crash_neighbor(
    seeds: List[SeedMeta],
    n: int,
    tracker: Optional["SeedTracker"],
) -> List[SeedMeta]:
    """
    Crash-neighbour exploitation: prioritise seeds in the lineage of
    confirmed crashes.  Falls back to EXPLOIT_DISTANCE if no crashes yet.
    """
    if tracker is None or tracker.crash_parent_count == 0:
        return _exploit_distance(seeds, n, tracker)

    crash_parents = [s for s in seeds if tracker.is_crash_parent(s.seed_id)]
    others        = [s for s in seeds if not tracker.is_crash_parent(s.seed_id)]

    crash_parents.sort(key=lambda s: _score(s, tracker), reverse=True)
    others.sort(key=lambda s: _score(s, tracker), reverse=True)

    combined = crash_parents[:n] + others[: max(0, n - len(crash_parents))]
    return combined[:n]


def _amplify_function(
    seeds: List[SeedMeta],
    n: int,
    tracker: Optional["SeedTracker"],
    classifier: Optional["FunctionSeedClassifier"],
    amplify_copies: int,
) -> List[SeedMeta]:
    """
    Inject K copies of each function seed so AFL's internal power schedule
    allocates proportionally more energy to target-adjacent inputs.

    Falls back to CRASH_NEIGHBOR if no function seeds are known yet.
    """
    if classifier is None:
        return _crash_neighbor(seeds, n, tracker)

    function_seeds = [s for s in seeds if classifier.is_function_seed(s.seed_id)]
    if not function_seeds:
        return _crash_neighbor(seeds, n, tracker)

    function_seeds.sort(key=lambda s: _score(s, tracker), reverse=True)

    max_unique = max(1, n // amplify_copies)
    result: List[SeedMeta] = []
    for seed in function_seeds[:max_unique]:
        result.extend([seed] * amplify_copies)

    return result[:n]


def _diversify(
    seeds: List[SeedMeta],
    n: int,
    tracker: Optional["SeedTracker"],
) -> List[SeedMeta]:
    """
    Stratified sample across mutation-operator buckets, restricted to
    productive seeds (DISTANT and EXHAUSTED seeds excluded).
    """
    productive = [s for s in seeds if _score(s, tracker) > 0.15]
    if not productive:
        productive = seeds

    buckets: dict = defaultdict(list)
    for s in productive:
        key = s.op or "orig"
        buckets[key].append(s)

    for key in buckets:
        buckets[key].sort(key=lambda s: _score(s, tracker), reverse=True)

    selected: List[SeedMeta] = []
    per_bucket = max(1, n // len(buckets))
    for bucket in buckets.values():
        selected.extend(bucket[:per_bucket])
        if len(selected) >= n:
            break

    return selected[:n]


def _explore(
    seeds: List[SeedMeta],
    n: int,
    tracker: Optional["SeedTracker"],
) -> List[SeedMeta]:
    """
    Maximise bitmap diversity: prefer +cov seeds, weighted by directed
    fertility so we don't promote already-exhausted coverage seeds.
    """
    cov     = sorted([s for s in seeds if s.has_cov],
                     key=lambda s: _score(s, tracker), reverse=True)
    non_cov = sorted([s for s in seeds if not s.has_cov],
                     key=lambda s: _score(s, tracker), reverse=True)
    return (cov + non_cov)[:n]


def _neutral(
    seeds: List[SeedMeta],
    n: int,
    tracker: Optional["SeedTracker"],
) -> List[SeedMeta]:
    """
    Inject top-scored seeds without amplification — let AFL's own scheduler
    pick the mutation strategy for each seed.
    """
    return sorted(seeds, key=lambda s: _score(s, tracker), reverse=True)[:n]
