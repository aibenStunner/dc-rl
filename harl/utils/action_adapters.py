"""Action adapters: a continuous action played as one of the simulator's discrete actions.

Every SustainDC agent takes one of three actions, 0, 1 or 2. haddpg, hatd3, maddpg and matd3 act on a Box action
instead, so the thesis pipeline runs them behind the three-bin adapter, the spec's "Continuous adapter": a value in
[-1, 1] below -1/3 is action 0, above 1/3 is action 2, and anything else, -1/3 and 1/3 included, is action 1. The
policy learns a continuous signal that the environment quantizes, a different control problem from the discrete
algorithms', so the pipeline reports these four in a table of their own.

``pipeline_lockstep.action_adapter: three_bin`` turns the adapter on in the pipeline environment
(``harl.envs.sustaindc.pipeline_env``): each learner acts on ``three_bin_space()`` and the wrapper applies
``three_bins`` before anything acts. Validation, the pipeline's transfer gate and its month scorer play the same
environment without the adapter and quantize in the actor (``harl.utils.pretrained_actors.ThreeBinActor``), so the
one function here is the only rule that turns an action into a bin.

A value is compared as the number it is. A float32 action is widened to a Python float exactly, so
``float32(1/3)``, which lies just above 1/3, is action 2 wherever it is quantized.
"""
from __future__ import annotations

import math

import numpy as np
from gymnasium import spaces

THREE_BIN = 'three_bin'
# The adapters ``pipeline_lockstep.action_adapter`` accepts.
ACTION_ADAPTERS = (THREE_BIN,)
LOW_EDGE = -1.0 / 3.0
HIGH_EDGE = 1.0 / 3.0


def three_bin(value: float) -> int:
    """Action 0 below -1/3, action 2 above 1/3, else action 1; -1/3 and 1/3 are action 1. NaN is refused."""
    value = float(value)
    if math.isnan(value):
        raise ValueError('three_bin got NaN, which is no action')
    if value < LOW_EDGE:
        return 0
    if value > HIGH_EDGE:
        return 2
    return 1


def three_bins(values) -> tuple[int, ...]:
    """``three_bin`` of every value of ``values``, any shape, in flat order."""
    return tuple(three_bin(value) for value in np.asarray(values).reshape(-1))


def three_bin_space() -> spaces.Box:
    """The action space of a learner behind the adapter: a fresh ``Box(-1, 1, (1,))``, float32.

    Fresh on every call, because a runner seeds each agent's space for its random warm-up actions.
    """
    return spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
