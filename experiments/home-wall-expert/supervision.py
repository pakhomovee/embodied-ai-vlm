"""Pair a causal two-camera observation with the action issued at that control.

This module has no replay, optimizer, reward or dataset writer. Use it on
a live demonstration branch. The simulator keeps its actual timing, pending
commands, stochastic process and accumulated contact evidence.
"""

from dataclasses import dataclass

from environment import Action, State, WallCopyTask
from expert import Expert


@dataclass(frozen=True)
class Decision:
    observation: dict
    target: Action


def _target(result) -> Action | None:
    if result.stop:
        return None
    arm = result.action.arm.copy()
    arm.flags.writeable = False
    return Action(arm, bool(result.action.close))


def label_only(state: State, expert: Expert | None = None) -> Action | None:
    """Return the DAgger label at an arbitrary pre-action boundary.

    The caller retains the choice of which action to execute. This function
    has no task, camera, queue, recorder or student reference to advance.
    """
    return _target((Expert() if expert is None else expert).decide(state))


def issue_one(
    task: WallCopyTask, expert: Expert, *, privileged: bool, normalized: bool = False
) -> Decision | None:
    """Observe, request and apply one bounded command. Return None on an expert stop.

    The optional episode features belong only to the observation. The target
    is always a copy of the five requested reported angles and close intent
    before any delayed target is delivered to the simulator.
    """
    if task.done:
        raise RuntimeError("episode over")
    at = task.i
    observation = task.observe(privileged=privileged, normalized=normalized)
    result = expert.decide(task.state())
    action = result.action
    if result.stop:
        task.stop = result.stop
        return None
    if observation["control"] != at or task.i != at:
        raise RuntimeError("observation or command is stale")
    label = _target(result)
    assert label is not None
    if task.recorder is not None:
        task.recorder.phase = result.phase
        task.recorder.cell = result.cell
        task.recorder.body = result.body
    task.step(action, expert=True)
    return Decision(observation, label)
