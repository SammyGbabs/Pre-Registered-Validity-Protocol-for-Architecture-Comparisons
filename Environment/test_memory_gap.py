"""Tests for the recall-gap ladder: the properties the pre-registration relies on."""
import itertools

import numpy as np
import pytest

from Environment.memory_gap import (CONTEXTS, CORRIDOR_STEPS, FRAME_DIM, MemoryGapEnv,
                                    stack_can_solve)

RUNGS = (0, 2, 4, 6, 8, 10)


def passive_frames(gap, k, context):
    env = MemoryGapEnv(gap, k)
    obs, _ = env.reset(options={"context": context})
    out = [obs]
    for _ in range(CORRIDOR_STEPS):
        obs, r, term, trunc, _ = env.step(0)
        assert r == 0 and not term and not trunc
        out.append(obs)
    return out, env


@pytest.mark.parametrize("gap,k", list(itertools.product(range(CORRIDOR_STEPS + 1), (1, 4, 8))))
def test_window_contains_cue_iff_theory_says_so(gap, k):
    """Contexts (cue, upper) and (other cue, upper) must be separable iff d <= k-1."""
    for upper in (0, 1):
        a = passive_frames(gap, k, CONTEXTS.index((0, upper)))[0][-1]
        b = passive_frames(gap, k, CONTEXTS.index((1, upper)))[0][-1]
        assert (not np.array_equal(a, b)) == stack_can_solve(k, gap)


def test_only_cue_channel_differs_across_rungs():
    for c in range(4):
        ref = passive_frames(0, 1, c)[0]
        for gap in RUNGS:
            for f, r in zip(passive_frames(gap, 1, c)[0], ref):
                assert np.array_equal(f[:-2], r[:-2])


def test_cue_visible_for_exactly_the_right_steps():
    for gap in RUNGS:
        shown = [f[-2:].any() for f in passive_frames(gap, 1, 0)[0]]
        assert shown == [t <= CORRIDOR_STEPS - gap for t in range(CORRIDOR_STEPS + 1)]


def test_reward_and_arms_are_visible_at_junction():
    for c, (cue, upper) in enumerate(CONTEXTS):
        for action in (0, 1):
            frames, env = passive_frames(10, 1, c)
            view = frames[-1][:-2].reshape(4, -1)
            assert view[2].sum() == 1 and view[3].sum() == 1     # one key, one ball
            _, r, term, _, info = env.step(action)
            assert term and r == float((action == 0) == (cue == upper))
            assert info["is_success"] == bool(r)


def test_arm_order_is_identifiable_at_junction():
    a = passive_frames(10, 1, CONTEXTS.index((0, 0)))[0][-1]
    b = passive_frames(10, 1, CONTEXTS.index((0, 1)))[0][-1]
    assert not np.array_equal(a, b)


def test_active_mode_solvable_and_cue_stays_off_when_walking_back():
    for c, (cue, upper) in enumerate(CONTEXTS):
        env = MemoryGapEnv(6, 1, "active")
        env.reset(options={"context": c})
        for _ in range(CORRIDOR_STEPS):
            obs, *_ = env.step(2)
        env.step(0 if cue == upper else 1)
        _, r, term, _, _ = env.step(2)
        assert term and r == 1.0
    env.reset(options={"context": 0})
    for a in [2] * 6 + [0, 0] + [2] * 6:       # past the cut-off, turn round, walk back
        obs, *_ = env.step(a)
    assert env._grid_env.agent_pos[0] == 1 and not obs[-2:].any()


def test_shapes_and_validation():
    env = MemoryGapEnv(0, 4)
    assert env.reset(seed=0)[0].shape == (4 * FRAME_DIM,)
    for bad in (dict(gap=11), dict(gap=-1), dict(gap=0, stack_k=0), dict(gap=0, mode="x")):
        with pytest.raises(ValueError):
            MemoryGapEnv(**bad)


def test_seeded_reset_is_reproducible():
    def draws(s):
        e = MemoryGapEnv(0)
        e.reset(seed=s)
        return [(e.reset()[0], e._cue)[1] for _ in range(20)]
    assert draws(3) == draws(3) and len(set(draws(3))) == 2
