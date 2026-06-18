"""Classifies seeds using crash-derived edge masks."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set


class FunctionSeedClassifier:

    def __init__(
        self,
        afl_showmap: str,
        target_bin: str,
        target_args: List[str],
        amplify_copies: int = 3,
    ):
        self.afl_showmap     = afl_showmap
        self.target_bin      = target_bin
        self.target_args     = target_args
        self.amplify_copies  = amplify_copies

        self._classified: Dict[int, bool] = {}
        self._target_edge_set: Optional[Set[int]] = None
        self._processed_crash_files: Set[str] = set()

    def classify_round(
        self,
        seeds,
        out_dir: str,
        queue_dir: str,
    ) -> None:
        """
        Refresh the crash-edge mask from any new crash files and classify
        any seeds whose edge trace overlaps it. No per-seed showmap calls
        are made for non-crash seeds — that work is done by AFL's own
        distance-weighted power schedule.
        """
        self._refresh_target_mask(out_dir)

        if self._target_edge_set is None:
            return

        for seed in seeds:
            if seed.seed_id in self._classified:
                continue
            seed_path = Path(queue_dir) / seed.raw_name
            if not seed_path.exists():
                continue
            edges = self._run_showmap(seed_path)
            if edges is not None:
                self._classified[seed.seed_id] = bool(edges & self._target_edge_set)

    def is_function_seed(self, seed_id: int) -> bool:
        return self._classified.get(seed_id, False)

    def mark_function_seed(self, seed_id: int) -> None:
        """Externally mark a seed as a function seed (e.g. crash parent)."""
        self._classified[seed_id] = True

    def function_seed_count(self, seeds) -> int:
        return sum(1 for s in seeds if self.is_function_seed(s.seed_id))

    def _refresh_target_mask(self, out_dir: str) -> None:
        new_crashes: List[Path] = []
        for crash_dir in Path(out_dir).glob("crashes*"):
            if not crash_dir.is_dir():
                continue
            for f in crash_dir.iterdir():
                if (f.is_file()
                        and f.name not in ("README.txt", ".gitkeep")
                        and f.name not in self._processed_crash_files):
                    new_crashes.append(f)

        if not new_crashes:
            return

        combined: Set[int] = set(self._target_edge_set or [])
        for cf in new_crashes[:20]:
            self._processed_crash_files.add(cf.name)
            edges = self._run_showmap(cf)
            if edges:
                combined |= edges

        if combined != self._target_edge_set:
            self._target_edge_set = combined
            for sid in list(self._classified.keys()):
                if not self._classified[sid]:
                    del self._classified[sid]

    def _run_showmap(self, input_path: Path) -> Optional[Set[int]]:
        if not Path(self.afl_showmap).exists():
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            map_path = Path(tmpdir) / "map"

            if "@@" in self.target_args:
                cmd = (
                    [self.afl_showmap, "-q", "-o", str(map_path),
                     "-i", str(input_path),
                     "--", self.target_bin]
                    + self.target_args
                )
                stdin_data = None
            else:
                cmd = (
                    [self.afl_showmap, "-q", "-o", str(map_path),
                     "--", self.target_bin]
                    + self.target_args
                )
                try:
                    stdin_data = input_path.read_bytes()
                except OSError:
                    return None

            try:
                subprocess.run(
                    cmd, input=stdin_data, capture_output=True, timeout=10,
                )
            except (subprocess.TimeoutExpired, OSError, FileNotFoundError):
                return None

            if not map_path.exists():
                return None

            edges: Set[int] = set()
            try:
                for line in map_path.read_text().splitlines():
                    if ":" in line:
                        try:
                            edges.add(int(line.split(":")[0]))
                        except ValueError:
                            pass
            except OSError:
                return None

            return edges
