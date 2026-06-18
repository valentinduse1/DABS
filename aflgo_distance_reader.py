"""Reads per-seed mean distance using AFLGo's shared-memory accumulator."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import struct
import subprocess
from pathlib import Path
from typing import List, Optional

MAP_SIZE   = 1 << 16
SHM_TOTAL  = MAP_SIZE + 16
_SHM_ENV   = "__AFL_SHM_ID"

_IPC_PRIVATE = 0
_IPC_CREAT   = 0o1000
_IPC_RMID    = 0
_SHM_MODE    = 0o600


class AFLGoDistanceReader:
    """Reads the mean AFLGo distance for a seed without running AFL."""

    def __init__(
        self,
        target_bin: str,
        target_args: List[str],
        timeout: int = 10,
    ):
        self.target_bin  = target_bin
        self.target_args = target_args
        self.timeout     = timeout

        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        libc.shmat.restype  = ctypes.c_void_p
        libc.shmctl.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self._libc = libc

        shm_id = libc.shmget(_IPC_PRIVATE, SHM_TOTAL, _IPC_CREAT | _SHM_MODE)
        if shm_id < 0:
            raise OSError(f"shmget failed (errno {ctypes.get_errno()})")
        self._shm_id = shm_id

        addr = libc.shmat(shm_id, None, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            libc.shmctl(shm_id, _IPC_RMID, None)
            raise OSError(f"shmat failed (errno {ctypes.get_errno()})")
        self._buf = (ctypes.c_uint8 * SHM_TOTAL).from_address(addr)

    def read_distance(self, seed_path: Path) -> float:
        """
        Run the target binary on seed_path and return its mean AFLGo distance.
        Returns -1.0 on timeout, exec error, or if the binary hit zero
        instrumented BBs (e.g. early parse failure).
        Lower values = closer to the directed target region.
        """
        ctypes.memset(self._buf, 0, SHM_TOTAL)

        env = os.environ.copy()
        env[_SHM_ENV] = str(self._shm_id)

        if "@@" in self.target_args:
            args = [
                self.target_bin if a != "@@" else str(seed_path)
                for a in [self.target_bin] + self.target_args
            ]
            stdin_data = None
        else:
            args = [self.target_bin] + self.target_args
            try:
                stdin_data = seed_path.read_bytes()
            except OSError:
                return -1.0

        try:
            subprocess.run(
                args,
                input=stdin_data,
                env=env,
                capture_output=True,
                timeout=self.timeout,
            )
        except (subprocess.TimeoutExpired, OSError, FileNotFoundError):
            return -1.0

        raw = bytes(self._buf)
        total_dist  = struct.unpack_from("<Q", raw, MAP_SIZE)[0]
        total_count = struct.unpack_from("<Q", raw, MAP_SIZE + 8)[0]
        return total_dist / total_count if total_count > 0 else -1.0

    def close(self) -> None:
        if self._shm_id is not None:
            self._libc.shmctl(self._shm_id, _IPC_RMID, None)
            self._shm_id = None

    def __del__(self) -> None:
        self.close()
