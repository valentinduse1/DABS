"""AFLGo continuous campaign manager."""

import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import List, Optional


class AFLRunner:
    """Manages a continuous AFLGo campaign."""

    def __init__(
        self,
        aflgo_fuzz: str,
        target_bin: str,
        target_args: List[str],
        out_dir: str,
        round_sec: int = 300,
        afl_flags: Optional[List[str]] = None,
    ):
        self.aflgo_fuzz  = aflgo_fuzz
        self.target_bin  = target_bin
        self.target_args = target_args
        self.out_dir     = Path(out_dir)
        self.round_sec   = round_sec
        self.afl_flags   = afl_flags or ["-m", "none", "-z", "exp", "-c", "45m"]
        self._proc: Optional[subprocess.Popen] = None
        self._init_in_dir = self.out_dir.parent / "_dabs_init_in"

    def launch(self, seeds: List[str], init_timeout: int = 60) -> None:
        """
        Start AFL for the first time with an explicit seed corpus.
        Call once before the round loop.  AFL will run continuously until
        stop() is called at the end of the campaign.
        """
        self._prepare_init_corpus(seeds)
        cmd = (
            [self.aflgo_fuzz]
            + ["-i", str(self._init_in_dir)]
            + ["-o", str(self.out_dir)]
            + self.afl_flags
            + ["--", self.target_bin]
            + self.target_args
        )
        out_log = self.out_dir / "afl_out_launch.log"
        self._proc = subprocess.Popen(
            cmd,
            stdout=open(out_log, "w"),
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
            env={**os.environ, "AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES": "1"},
        )
        self._wait_for_init(init_timeout, out_log=out_log)
        print(f"[afl_runner] AFL launched (pid={self._proc.pid}), "
              f"running continuously for the full campaign.")

    def resume(self, init_timeout: int = 900) -> List[str]:
        """
        Resume AFL from an existing output directory (--resume flag).
        Used when restarting an interrupted campaign.  AFL is started ONCE
        with -i - and then left running without further restarts.
        Returns empty list (no dropped seeds; live injection has no calibration).
        """
        self._stop_current()
        cmd = (
            [self.aflgo_fuzz]
            + ["-i", "-"]
            + ["-o", str(self.out_dir)]
            + self.afl_flags
            + ["--", self.target_bin]
            + self.target_args
        )
        stats_path = self.out_dir / "fuzzer_stats"
        if stats_path.exists():
            stats_path.unlink()

        out_log = self.out_dir / "afl_out_resume.log"
        self._proc = subprocess.Popen(
            cmd,
            stdout=open(out_log, "w"),
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
            env={**os.environ, "AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES": "1"},
        )
        self._wait_for_init(init_timeout, out_log=out_log)
        print(f"[afl_runner] AFL resumed (pid={self._proc.pid}), "
              f"running continuously for the remaining campaign.")
        return []

    def inject_seeds(self, seeds: List[str]) -> List[str]:
        """
        Inject prioritised seeds into AFL's live queue directory.

        Copies seed files directly into out_dir/queue/ with new IDs above the
        current maximum.  AFL picks them up on the next queue scan cycle.
        No AFL restart — no calibration overhead — no bitmap rebuild noise.

        Returns an empty list (live injection never drops seeds).
        """
        if seeds:
            self._write_seeds_to_queue(seeds)
        return []

    def wait_round(self) -> None:
        """
        Block for round_sec seconds while AFL fuzzes in the background.
        Checks AFL health every 10 s; prints a warning if AFL has exited.
        """
        deadline = time.time() + self.round_sec
        while time.time() < deadline:
            remaining = deadline - time.time()
            time.sleep(min(10.0, remaining))
            if self._proc is not None and self._proc.poll() is not None:
                print(f"[afl_runner] WARNING: AFL exited unexpectedly "
                      f"(rc={self._proc.returncode}). "
                      f"Attempting restart...")
                self._restart_afl()
                break

    def stop(self) -> None:
        """Kill AFL at the end of the campaign."""
        self._stop_current()

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _prepare_init_corpus(self, seeds: List[str]) -> None:
        if self._init_in_dir.exists():
            shutil.rmtree(self._init_in_dir)
        self._init_in_dir.mkdir(parents=True)
        if not seeds:
            (self._init_in_dir / "seed").write_bytes(b"A")
            return
        for src in seeds:
            shutil.copy2(src, self._init_in_dir / Path(src).name)

    MAX_INJECT_BYTES: int = 32_768

    def _write_seeds_to_queue(self, seeds: List[str]) -> None:
        """
        Copy seeds into out_dir/queue/ with IDs above the current maximum.
        Skips seeds larger than MAX_INJECT_BYTES.
        """
        queue_dir = self.out_dir / "queue"
        queue_dir.mkdir(parents=True, exist_ok=True)

        max_id = -1
        for entry in queue_dir.iterdir():
            if entry.name.startswith("id:"):
                try:
                    max_id = max(max_id, int(entry.name.split(",")[0][3:]))
                except ValueError:
                    pass

        inject_idx = max_id + 1
        existing   = {e.name for e in queue_dir.iterdir() if e.is_file()}

        skipped_large = 0
        injected      = 0
        for src in seeds:
            src_path = Path(src)
            try:
                size = src_path.stat().st_size
            except OSError:
                continue
            if size > self.MAX_INJECT_BYTES:
                skipped_large += 1
                continue

            src_id_m = re.match(r"^id:(\d+)", src_path.name)
            orig_tag = f"id:{src_id_m.group(1)}" if src_id_m else src_path.name[:32]
            afl_name = f"id:{inject_idx:06d},src:000000,op:dabs_inject,orig:{orig_tag}"
            if afl_name not in existing:
                shutil.copy2(src, queue_dir / afl_name)
                inject_idx += 1
                injected   += 1

        if skipped_large:
            print(f"[afl_runner] Skipped {skipped_large} large seeds "
                  f"(>{self.MAX_INJECT_BYTES // 1024} KB)")
        if injected:
            print(f"[afl_runner] Injected {injected} seeds into live queue "
                  f"(AFL pid={self._proc.pid if self._proc else '?'})")

    def _restart_afl(self) -> None:
        """Emergency restart when AFL exits unexpectedly during a round."""
        self._stop_current()
        cmd = (
            [self.aflgo_fuzz]
            + ["-i", "-"]
            + ["-o", str(self.out_dir)]
            + self.afl_flags
            + ["--", self.target_bin]
            + self.target_args
        )
        stats_path = self.out_dir / "fuzzer_stats"
        if stats_path.exists():
            stats_path.unlink()
        out_log = self.out_dir / "afl_out_restart.log"
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=open(out_log, "w"),
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
                env={**os.environ, "AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES": "1"},
            )
            self._wait_for_init(120, out_log=out_log)
            print(f"[afl_runner] AFL restarted (pid={self._proc.pid})")
        except RuntimeError as e:
            print(f"[afl_runner] Emergency restart failed: {e}")

    def _wait_for_init(self, timeout: int, out_log: Optional[Path] = None) -> None:
        """Block until fuzzer_stats appears, indicating AFL has initialised."""
        stats_path = self.out_dir / "fuzzer_stats"
        deadline   = time.time() + timeout
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                msg = (
                    f"AFL exited prematurely (rc={self._proc.returncode}); "
                    f"check binary path and afl_flags"
                )
                if out_log and Path(out_log).exists():
                    err_text = Path(out_log).read_text().strip()
                    if err_text:
                        msg += f"\nAFL output:\n{err_text[-2000:]}"
                raise RuntimeError(msg)
            if stats_path.exists():
                return
            time.sleep(1)
        raise RuntimeError(f"AFL did not write fuzzer_stats within {timeout}s")

    def _stop_current(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self._proc = None
