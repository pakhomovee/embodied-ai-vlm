"""Equality of two independent decision queries. No simulator access."""

import hashlib
import pickle


def fingerprint(v):
    return hashlib.sha256(pickle.dumps(v, protocol=5)).digest()


def signature(out):
    return (
        out.phase,
        out.body,
        out.cell,
        out.stop,
        tuple(map(float, out.action.arm)),
        bool(out.action.close),
    )


def assert_same(a, b, t):
    if signature(a) != signature(b) or a.action.arm.tobytes() != b.action.arm.tobytes():
        raise AssertionError(dict(control=t, first=signature(a), other=signature(b)))


def issued_record(phase, body, cell, arm, close):
    """Canonical wire record, shared by the independent file audit."""
    import struct

    if len(arm) != 5 or len(phase) > 18:
        raise ValueError("inconsistent action fields")
    return struct.pack("<18sbb5d?", phase.encode("ascii"), int(body), int(cell), *arm, bool(close))


def verify_pairs(outcome, controls):
    """Bind the online equality check to the actual executed suffix."""
    if not outcome["triggered"]:
        if outcome["passed"]:
            raise ValueError("passed without handoff")
        return
    start = outcome["handoff"]
    if start is None or not 0 <= start <= len(controls):
        raise ValueError("invalid handoff")
    q = outcome["queries"]
    if not (
        q["executed"] == len(controls) - start
        and q["calls"] == q["fresh_comparisons"]
        and q["executed"] <= q["calls"] <= q["executed"] + 1
    ):
        raise ValueError("unverified expert decision count")
    digest = hashlib.sha256()
    for command in controls[start:]:
        digest.update(
            issued_record(
                command["phase"].decode(),
                command["body"],
                command["cell"],
                command["reported"],
                command["close"],
            )
        )
    if digest.hexdigest() != q["decision_sha256"]:
        raise ValueError("a compared action differed from the executed label")
