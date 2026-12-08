"""train_vl.scan with scored rewards (CPU, a stand-in trainer).

A block waits without a scored file or with one made from a different input (annotation finished since); with a
matching one it takes the scored rewards; a block after the rounds the trainer holds gets rebuild_from; a block
before them is orphaned; replay blocks are just blocks of another game id.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.train_vl import scan  # noqa: E402


class Stand:
    def __init__(self, positions):
        self.positions = positions

    def position(self, gid):
        return self.positions.get(gid, 0)


blocks = Path(tempfile.mkdtemp())
for d in ("ready", "scored", "orphan"):
    (blocks / d).mkdir()


def block(gid, k, r0, **kw):
    info = dict(gid=gid, block=k, from_round=r0, rounds=4, rewards=[0.0] * 4, parts={}, time=k, **kw)
    (blocks / "ready" / f"{gid}-b{k:05d}.json").write_text(json.dumps(info))


def scored(gid, k, rewards, **inp):
    (blocks / "scored" / f"{gid}-b{k:05d}.json").write_text(json.dumps(dict(
        rewards=rewards, parts={"x": rewards}, input=dict(annotate=False, thinking_done=False) | inp)))


block("g1", 0, 0)                                    # no scored file: waits
block("g2", 3, 12)
scored("g2", 3, [1.0] * 4)                           # trainer holds 12 rounds: plain
block("g3", 5, 20)
scored("g3", 5, [0.5] * 4)                           # trainer holds 8 rounds: rebuild 8-20
block("g4", 1, 4, annotate=True, thinking_done=True)
scored("g4", 1, [2.0] * 4, annotate=True)            # scored before annotation finished: waits
block("g5", 0, 0)
scored("g5", 0, [3.0] * 4)                           # trainer holds 8 rounds of g5: orphan
block("rp0-g9", 0, 8, replay=True)
scored("rp0-g9", 0, [0.25] * 4)                      # replay game from round 8: rebuild 0-8
nxt, _ = scan(blocks, Stand(dict(g2=12, g3=8, g5=8)), True)
ok = sorted(nxt) == ["g2", "g3", "rp0-g9"]
ok &= nxt["g2"]["rewards"] == [1.0] * 4 and nxt["g2"]["rebuild_from"] is None and nxt["g2"]["parts"] == {"x": [1.0] * 4}
ok &= nxt["g3"]["rebuild_from"] == 8 and nxt["rp0-g9"]["rebuild_from"] == 0
ok &= (blocks / "orphan" / "g5-b00000.json").exists()
scored("g4", 1, [2.0] * 4, annotate=True, thinking_done=True)
nxt, _ = scan(blocks, Stand(dict(g2=12, g3=8, g4=4)), True)
ok &= "g4" in nxt and nxt["g4"]["rewards"] == [2.0] * 4 and "g1" not in nxt
nxt, _ = scan(blocks, Stand(dict(g2=12, g3=8, g4=4)), False)
ok &= "g1" in nxt and nxt["g1"]["rewards"] == [0.0] * 4
print("PASS" if ok else "FAIL")
