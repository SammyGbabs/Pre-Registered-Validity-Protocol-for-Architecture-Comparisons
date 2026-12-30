"""
Environment/memory_gap.py — fixed-map cue-recall task with a recall-gap dial.
=============================================================================
One 13x13 MiniGrid-Memory map. The ONLY thing that changes across the ladder is
``gap`` (d): the cue channel switches off, for good, once the agent has been
closer than d steps to the junction. Map, horizon, reward and observation shape
are constant. See docs/RL_POSITIVE_CONTROL_PREREGISTRATION.md.

mode="passive": the agent is carried down the corridor and acts once, at the
    junction (0 = upper arm, 1 = lower arm). Earlier actions are ignored, so the
    cue cannot be stored in behaviour and a k-frame window suffices iff d <= k-1.
mode="active":  the agent steers (0 = left, 1 = right, 2 = forward).
"""
from __future__ import annotations

from collections import deque
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.core.world_object import Ball, Key
from minigrid.envs.memory import MemoryEnv

SIZE = 13
START_X = 1
JUNCTION_X = SIZE - 2
CORRIDOR_STEPS = JUNCTION_X - START_X          # 10: the largest usable gap
CHANNELS = tuple(OBJECT_TO_IDX[n] for n in ("empty", "wall", "key", "ball"))
FRAME_DIM = 7 * 7 * len(CHANNELS) + 2          # local view one-hot + cue one-hot
CONTEXTS = tuple((cue, upper) for cue in (0, 1) for upper in (0, 1))  # 0=key 1=ball


def stack_can_solve(k: int, gap: int) -> bool:
    """True iff the cue is still inside a k-frame window at the junction (passive)."""
    return gap <= k - 1


class MemoryGapEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, gap: int, stack_k: int = 1, mode: str = "passive",
                 max_steps: int = 100) -> None:
        if not 0 <= gap <= CORRIDOR_STEPS:
            raise ValueError(f"gap must be in [0, {CORRIDOR_STEPS}], got {gap}")
        if stack_k < 1:
            raise ValueError(f"stack_k must be >= 1, got {stack_k}")
        if mode not in ("passive", "active"):
            raise ValueError(f"mode must be 'passive' or 'active', got {mode!r}")
        self.gap, self.stack_k, self.mode, self.max_steps = gap, stack_k, mode, max_steps
        self._grid_env = MemoryEnv(size=SIZE)
        self.action_space = spaces.Discrete(2 if mode == "passive" else 3)
        self.observation_space = spaces.Box(0.0, 1.0, (FRAME_DIM * stack_k,), np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        """``options={"context": i}`` pins one of the four CONTEXTS (used by eval)."""
        super().reset(seed=seed)
        options = options or {}
        i = options["context"] if "context" in options else self.np_random.integers(4)
        self._cue, upper = CONTEXTS[int(i)]
        self._correct_up = self._cue == upper

        g = self._grid_env
        g.reset(seed=0)                                    # layout is the same for any seed
        self._mid = g.height // 2
        g.grid.set(1, self._mid - 1, None)                 # the cue lives ONLY in its channel
        kinds = (Key, Ball)
        g.grid.set(JUNCTION_X, self._mid - 2, kinds[upper]("green"))
        g.grid.set(JUNCTION_X, self._mid + 2, kinds[1 - upper]("green"))
        g.agent_pos, g.agent_dir = np.array((START_X, self._mid)), 0

        self._steps, self._max_x = 0, START_X
        blank = np.zeros(FRAME_DIM, np.float32)
        self._frames = deque([blank] * self.stack_k, maxlen=self.stack_k)
        return self._observe(), {}

    def _observe(self) -> np.ndarray:
        g = self._grid_env
        kind = g.gen_obs()["image"][:, :, 0]
        view = np.stack([kind == c for c in CHANNELS]).astype(np.float32).ravel()
        cue = np.zeros(2, np.float32)
        if self._max_x <= JUNCTION_X - self.gap:
            cue[self._cue] = 1.0
        self._frames.append(np.concatenate([view, cue]))
        return np.concatenate(self._frames)

    def step(self, action: int):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}")
        g = self._grid_env
        self._steps += 1
        chose_up: Optional[bool] = None
        if self.mode == "passive":
            if g.agent_pos[0] == JUNCTION_X:
                chose_up = action == 0
            else:
                g.agent_pos = np.array((g.agent_pos[0] + 1, self._mid))
        elif action < 2:
            g.agent_dir = (g.agent_dir + (1 if action == 1 else -1)) % 4
        else:
            nxt = g.front_pos
            cell = g.grid.get(*nxt)
            if cell is None or cell.can_overlap():
                g.agent_pos = np.array(nxt)
                if nxt[0] == JUNCTION_X and nxt[1] != self._mid:
                    chose_up = bool(nxt[1] < self._mid)
        self._max_x = max(self._max_x, int(g.agent_pos[0]))
        done = chose_up is not None
        success = done and chose_up == self._correct_up
        truncated = not done and self._steps >= self.max_steps
        return self._observe(), float(success), done, truncated, {"is_success": bool(success)}
