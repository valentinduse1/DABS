"""Closed-loop scheduling phase controller."""


class DynamicPhaseController:
    EXPLORE        = 0
    EXPLOIT        = 1
    CRASH_AMPLIFY  = 2

    PHASE_NAMES = ["EXPLORE", "EXPLOIT", "CRASH_AMPLIFY"]

    def __init__(
        self,
        theta_high: float = 0.15,
        theta_low:  float = 0.05,
        amplify_rounds: int = 3,
        stagnation_limit_sec: float = 600.0,
    ):
        self.theta_high           = theta_high
        self.theta_low            = theta_low
        self.amplify_rounds       = amplify_rounds
        self.stagnation_limit_sec = stagnation_limit_sec

        self._phase                    = self.EXPLORE
        self._amplify_rounds_remaining = 0

    def update(
        self,
        function_seed_ratio: float,
        new_crashes: int,
        stagnation_sec: float = 0.0,
    ) -> int:
        """Update and return the current phase."""
        if self._phase == self.CRASH_AMPLIFY:
            self._amplify_rounds_remaining -= 1
            if self._amplify_rounds_remaining <= 0:
                self._phase = self.EXPLOIT

        elif self._phase == self.EXPLOIT:
            if new_crashes > 0:
                self._phase                    = self.CRASH_AMPLIFY
                self._amplify_rounds_remaining = self.amplify_rounds
            elif stagnation_sec >= self.stagnation_limit_sec:
                self._phase = self.EXPLORE
            elif function_seed_ratio < self.theta_low:
                self._phase = self.EXPLORE

        elif self._phase == self.EXPLORE:
            if (function_seed_ratio > self.theta_high
                    and stagnation_sec < self.stagnation_limit_sec):
                self._phase = self.EXPLOIT

        return self._phase

    @property
    def phase(self) -> int:
        return self._phase

    @property
    def phase_name(self) -> str:
        return self.PHASE_NAMES[self._phase]

    def as_feature(self) -> float:
        """Encode phase for the context vector."""
        return self._phase / 2.0
