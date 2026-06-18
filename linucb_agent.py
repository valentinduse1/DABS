"""LinUCB contextual bandit agent."""

import numpy as np
from typing import List, Tuple


ACTION_NAMES = [
    "EXPLOIT_DISTANCE",
    "EXPLOIT_RECENT",
    "CRASH_NEIGHBOR",
    "AMPLIFY_FUNCTION",
    "DIVERSIFY",
    "EXPLORE",
    "NEUTRAL",
]
N_ACTIONS = len(ACTION_NAMES)


class LinUCBAgent:
    """Disjoint LinUCB model with one ridge-regression model per action."""

    def __init__(self, n_features: int, alpha: float = 1.0):
        self.alpha = alpha
        self.d     = n_features

        self.A = [np.identity(n_features) for _ in range(N_ACTIONS)]
        self.b = [np.zeros(n_features)    for _ in range(N_ACTIONS)]

    def select_action(self, context: List[float]) -> Tuple[int, np.ndarray]:
        """Return the selected action and the full UCB score vector."""
        x      = np.array(context, dtype=float)
        scores = np.zeros(N_ACTIONS)

        for a in range(N_ACTIONS):
            A_inv     = np.linalg.inv(self.A[a])
            theta_a   = A_inv @ self.b[a]
            scores[a] = theta_a @ x + self.alpha * np.sqrt(x @ A_inv @ x)

        return int(np.argmax(scores)), scores

    def update(self, action: int, context: List[float], reward: float) -> None:
        """Incremental ridge-regression update for the chosen action."""
        x = np.array(context, dtype=float)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x

    def save(self, path: str) -> None:
        np.savez(path, A=np.stack(self.A), b=np.stack(self.b), alpha=[self.alpha])

    @classmethod
    def load(cls, path: str) -> "LinUCBAgent":
        data   = np.load(path + ".npz")
        n_feat = data["A"].shape[1]
        agent  = cls(n_features=n_feat, alpha=float(data["alpha"][0]))
        n_saved = data["A"].shape[0]
        for a in range(min(N_ACTIONS, n_saved)):
            agent.A[a] = data["A"][a]
            agent.b[a] = data["b"][a]
        return agent
