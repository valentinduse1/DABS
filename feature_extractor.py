"""
Parses AFLGo runtime artifacts and exposes a normalized feature vector
for the contextual bandit scheduler.

Sources consumed:
  - {out_dir}/fuzzer_stats   : current campaign snapshot
  - {out_dir}/plot_data      : time-series metrics (one row per ~5 s)
  - {out_dir}/queue/         : per-seed filenames encode lineage metadata
"""

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class FuzzerStats:
    start_time: int = 0
    last_update: int = 0
    execs_done: int = 0
    execs_per_sec: float = 0.0
    paths_total: int = 0
    paths_favored: int = 0
    pending_favs: int = 0
    pending_total: int = 0
    max_depth: int = 0
    bitmap_cvg: float = 0.0
    unique_crashes: int = 0
    unique_hangs: int = 0
    last_path: int = 0
    last_crash: int = 0
    last_hang: int = 0
    cycles_done: int = 0


@dataclass
class PlotRow:
    unix_time: int
    cycles_done: int
    cur_path: int
    paths_total: int
    pending_total: int
    pending_favs: int
    map_size: float
    unique_crashes: int
    unique_hangs: int
    max_depth: int
    execs_per_sec: float


@dataclass
class SeedMeta:
    seed_id: int
    size_bytes: Optional[int]
    src_ids: List[int]
    op: Optional[str]
    has_cov: bool
    raw_name: str

def parse_fuzzer_stats(out_dir: str) -> FuzzerStats:
    path = Path(out_dir) / "fuzzer_stats"
    stats = FuzzerStats()
    if not path.exists():
        return stats

    kv: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                k, _, v = line.partition(":")
                kv[k.strip()] = v.strip()

    def _int(key: str) -> int:
        return int(kv.get(key, 0))

    def _float(key: str) -> float:
        raw = kv.get(key, "0")
        return float(raw.rstrip("%"))

    stats.start_time     = _int("start_time")
    stats.last_update    = _int("last_update")
    stats.execs_done     = _int("execs_done")
    stats.execs_per_sec  = _float("execs_per_sec")
    stats.paths_total    = _int("paths_total")
    stats.paths_favored  = _int("paths_favored")
    stats.pending_favs   = _int("pending_favs")
    stats.pending_total  = _int("pending_total")
    stats.max_depth      = _int("max_depth")
    stats.bitmap_cvg     = _float("bitmap_cvg")
    stats.unique_crashes = _int("unique_crashes")
    stats.unique_hangs   = _int("unique_hangs")
    stats.last_path      = _int("last_path")
    stats.last_crash     = _int("last_crash")
    stats.last_hang      = _int("last_hang")
    stats.cycles_done    = _int("cycles_done")
    return stats


def parse_plot_data(out_dir: str) -> List[PlotRow]:
    """Returns rows sorted ascending by unix_time. Empty list if file missing."""
    path = Path(out_dir) / "plot_data"
    rows: List[PlotRow] = []
    if not path.exists():
        return rows

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip().rstrip("%") for p in line.split(",")]
            if len(parts) < 11:
                continue
            try:
                rows.append(PlotRow(
                    unix_time     = int(parts[0]),
                    cycles_done   = int(parts[1]),
                    cur_path      = int(parts[2]),
                    paths_total   = int(parts[3]),
                    pending_total = int(parts[4]),
                    pending_favs  = int(parts[5]),
                    map_size      = float(parts[6]),
                    unique_crashes= int(parts[7]),
                    unique_hangs  = int(parts[8]),
                    max_depth     = int(parts[9]),
                    execs_per_sec = float(parts[10]),
                ))
            except ValueError:
                continue

    rows.sort(key=lambda r: r.unix_time)
    return rows


_SRC_RE  = re.compile(r"src:([0-9+]+)")
_ID_RE   = re.compile(r"^id:(\d+)")
_OP_RE   = re.compile(r"op:([^,]+)")
_SIZE_RE = re.compile(r"^id:\d+,(\d+),")


def parse_queue_meta(out_dir: str) -> List[SeedMeta]:
    queue_dir = Path(out_dir) / "queue"
    seeds: List[SeedMeta] = []
    if not queue_dir.exists():
        return seeds

    for entry in sorted(queue_dir.iterdir()):
        name = entry.name
        if entry.is_dir():
            continue

        id_m = _ID_RE.match(name)
        if not id_m:
            continue
        seed_id = int(id_m.group(1))

        size_m = _SIZE_RE.match(name)
        size = int(size_m.group(1)) if size_m else None

        src_m = _SRC_RE.search(name)
        src_ids: List[int] = []
        if src_m:
            for tok in src_m.group(1).split("+"):
                try:
                    src_ids.append(int(tok))
                except ValueError:
                    pass

        op_m = _OP_RE.search(name)
        op = op_m.group(1) if op_m else None

        has_cov = "+cov" in name

        seeds.append(SeedMeta(
            seed_id=seed_id,
            size_bytes=size,
            src_ids=src_ids,
            op=op,
            has_cov=has_cov,
            raw_name=name,
        ))

    seeds.sort(key=lambda s: s.seed_id)
    return seeds


def _rate_over_window(
    rows: List[PlotRow],
    attr: str,
    window_sec: int = 60,
) -> float:
    """Growth rate of `attr` over the last `window_sec` seconds, per second."""
    if len(rows) < 2:
        return 0.0
    latest = rows[-1]
    cutoff = latest.unix_time - window_sec
    baseline = next((r for r in reversed(rows) if r.unix_time <= cutoff), rows[0])
    dt = latest.unix_time - baseline.unix_time
    if dt <= 0:
        return 0.0
    return (getattr(latest, attr) - getattr(baseline, attr)) / dt


@dataclass
class SchedulerFeatures:
    paths_total: int
    paths_favored: int
    pending_favs: int
    pending_total: int
    exec_speed: float
    bitmap_cvg: float
    unique_crashes: int
    crash_file_count: int
    unique_hangs: int
    max_depth: int
    cycles_done: int

    elapsed_sec: float
    stagnation_sec: float
    path_growth_rate: float
    coverage_growth_rate: float
    pending_favored_ratio: float
    queue_growth_rate: float
    cov_seed_ratio: float

    fertile_seed_ratio: float = 0.0
    crash_parent_ratio: float = 0.0

    function_seed_count: int = 0
    function_seed_ratio: float = 0.0
    mean_target_distance_norm: float = 1.0
    phase: float = 0.0

    total_seeds: int = 0
    cov_seeds: int = 0
    op_distribution: Dict[str, int] = field(default_factory=dict)

    def as_vector(self) -> List[float]:
        """Flat float vector for use as bandit context. Order is stable (17-dim)."""
        return [
            self.path_growth_rate,
            self.coverage_growth_rate,
            self.stagnation_sec / 3600.0,
            self.pending_favored_ratio,
            self.queue_growth_rate,
            self.exec_speed / 10_000.0,
            float(self.unique_hangs),
            float(self.crash_file_count) / 50.0,
            float(self.max_depth),
            self.elapsed_sec / 3600.0,
            self.cov_seed_ratio,
            self.bitmap_cvg / 100.0,
            self.fertile_seed_ratio,
            self.crash_parent_ratio,
            self.function_seed_ratio,
            self.mean_target_distance_norm,
            self.phase,
        ]

    @property
    def feature_names(self) -> List[str]:
        return [
            "path_growth_rate",
            "coverage_growth_rate",
            "stagnation_hours",
            "pending_favored_ratio",
            "queue_growth_rate",
            "exec_speed_10k",
            "unique_hangs",
            "crash_file_count_norm",
            "max_depth",
            "elapsed_hours",
            "cov_seed_ratio",
            "bitmap_cvg_norm",
            "fertile_seed_ratio",
            "crash_parent_ratio",
            "function_seed_ratio",
            "mean_target_distance_norm",
            "phase",
        ]

def _count_crash_files(out_dir: str) -> int:
    """
    Stable crash count: number of crash files on disk, excluding README.txt.

    fuzzer_stats.unique_crashes is rebuilt from the crash-dedup bitmap on every
    AFL resume and can fluctuate. Counting files directly is monotonically
    non-decreasing and unaffected by AFL's internal dedup state.
    """
    crash_dir = Path(out_dir) / "crashes"
    if not crash_dir.exists():
        return 0
    return sum(
        1 for f in crash_dir.iterdir()
        if f.is_file() and f.name not in ("README.txt", ".gitkeep")
    )


class FeatureExtractor:
    """
    Reads AFLGo output directory and returns a SchedulerFeatures snapshot.

    Usage:
        extractor = FeatureExtractor("/path/to/out_cxxfilt_aflgo")
        features  = extractor.extract()
        vector    = features.as_vector()

    Optionally pass a SeedTracker to populate fertile_seed_ratio and
    crash_parent_ratio context features.
    """

    def __init__(self, out_dir: str, window_sec: int = 60):
        self.out_dir = out_dir
        self.window_sec = window_sec
        self._tracker = None

    def attach_tracker(self, tracker: object) -> None:
        """Attach a SeedTracker so fertility/crash features are populated."""
        self._tracker = tracker

    def extract(self) -> SchedulerFeatures:
        stats = parse_fuzzer_stats(self.out_dir)
        plot  = parse_plot_data(self.out_dir)
        seeds = parse_queue_meta(self.out_dir)

        elapsed_sec = (stats.last_update - stats.start_time) if stats.start_time else 0.0

        if stats.last_path > 0:
            stagnation_sec = float(stats.last_update - stats.last_path)
        else:
            stagnation_sec = elapsed_sec

        path_growth_rate     = _rate_over_window(plot, "paths_total", self.window_sec)
        coverage_growth_rate = _rate_over_window(plot, "map_size",    self.window_sec)
        pending_favored_ratio = stats.pending_favs / max(stats.paths_total, 1)

        cov_seeds   = sum(1 for s in seeds if s.has_cov)
        total_seeds = len(seeds)
        cov_seed_ratio = cov_seeds / max(total_seeds, 1)

        op_dist: Dict[str, int] = {}
        for s in seeds:
            if s.op:
                op_dist[s.op] = op_dist.get(s.op, 0) + 1

        if self._tracker is not None:
            crash_file_count = self._tracker.crash_count()
        else:
            crash_file_count = _count_crash_files(self.out_dir)

        fertile_seed_ratio = 0.0
        crash_parent_ratio = 0.0
        if self._tracker is not None and total_seeds > 0:
            fertile = sum(
                1 for s in seeds
                if self._tracker._states.get(s.seed_id) is not None
                and self._tracker._states[s.seed_id].offspring > 0
            )
            fertile_seed_ratio = fertile / total_seeds
            crash_parent_ratio = (
                sum(1 for s in seeds if self._tracker.is_crash_parent(s.seed_id))
                / total_seeds
            )

        return SchedulerFeatures(
            paths_total          = stats.paths_total,
            paths_favored        = stats.paths_favored,
            pending_favs         = stats.pending_favs,
            pending_total        = stats.pending_total,
            exec_speed           = stats.execs_per_sec,
            bitmap_cvg           = stats.bitmap_cvg,
            unique_crashes       = stats.unique_crashes,
            crash_file_count     = crash_file_count,
            unique_hangs         = stats.unique_hangs,
            max_depth            = stats.max_depth,
            cycles_done          = stats.cycles_done,
            elapsed_sec          = float(elapsed_sec),
            stagnation_sec       = float(stagnation_sec),
            path_growth_rate     = path_growth_rate,
            coverage_growth_rate = coverage_growth_rate,
            pending_favored_ratio= pending_favored_ratio,
            queue_growth_rate    = path_growth_rate,
            cov_seed_ratio       = cov_seed_ratio,
            fertile_seed_ratio   = fertile_seed_ratio,
            crash_parent_ratio   = crash_parent_ratio,
            total_seeds          = total_seeds,
            cov_seeds            = cov_seeds,
            op_distribution      = op_dist,
        )

if __name__ == "__main__":
    import sys
    import json

    out_dir = sys.argv[1] if len(sys.argv) > 1 else (
        "/home/gogu/binutils-2.30/build-aflgo-cxxfilt-final/out_cxxfilt_aflgo"
    )

    ex = FeatureExtractor(out_dir)
    f  = ex.extract()

    print(f"\n=== SchedulerFeatures from: {out_dir} ===\n")
    for name, val in zip(f.feature_names, f.as_vector()):
        print(f"  {name:<28s} {val:.6f}")

    print(f"\n  total_seeds:     {f.total_seeds}")
    print(f"  cov_seeds:       {f.cov_seeds}")
    print(f"  op_distribution: {json.dumps(f.op_distribution, indent=4)}")
    print(f"\n  Raw vector: {f.as_vector()}")
