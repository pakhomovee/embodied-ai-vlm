"""Round-82 selectors and latched close-and-lift in fitted joint coordinates."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from console.mt06_b import dummy_eval as mt
from scripts.mt06_grasp_lift import plan_ascent

RELEASE = Path(__file__).resolve().parents[2] / "runs/mt06/ec79519d"


def load():
    path = RELEASE / "runs/22854fb2efef489d8891df28c087a6ab/round-000082/checkpoint.pt"
    if not path.is_file() or not (RELEASE / "config.json").is_file():
        raise FileNotFoundError("Install round 82 with python console/team/prepare_mt82.py")
    hashes = {
        path: "5b5f2977cbd7b2feb2c7709456a8e95cd2d29b03a95b25bb25786643b27b8ae0",
        RELEASE / "config.json": "76f27967898b9dceda28b7df5f95afa89273ec15f481545b157ec12ab93c9777",
        **{RELEASE / name: mt.DIGESTS[name] for name in ("modeling_so101.py", "gripper.py")},
    }
    for file, digest in hashes.items():
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected round-82 runtime or checkpoint: {file}")
    cfg = json.loads((RELEASE / "config.json").read_text())
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if checkpoint["round"] != 82 or len(checkpoint["actors"]) != 3:
        raise ValueError("Expected three round-82 actors")
    device = os.getenv("MT06_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(3)
    runtime = mt._module("modeling_so101", RELEASE)
    actors = []
    for state in checkpoint["actors"]:
        actor = runtime.MultitaskPolicy(cfg["targets"])
        actor.load_state_dict(state, strict=True)
        actors.append(actor.to(device=device, memory_format=torch.channels_last).eval().requires_grad_(False))
    model = runtime.EnsemblePolicy(actors, checkpoint["switch_seed"], graphs=False)
    return model, mt._module("gripper", RELEASE).BinaryGripper(), cfg


class Policy(mt.DummyPolicy):
    def __init__(self, config, options):
        self.mode = options["mode"]
        self.member = options["member"]
        if self.mode not in ("single", "random_batch", "close_lift"):
            raise ValueError("Unknown MT mode")
        if type(self.member) is not int or self.member not in range(3):
            raise ValueError("MT member must be 0, 1, or 2")
        super().__init__(mt.DummyPolicyConfig(config.policy_type, options["seed"]), load=load,
                         alignment=getattr(config, "alignment", None))
        if self.mode != "random_batch":
            # The release samples uniformly from this list at each new chunk.
            self.model.models = [self.model.models[self.member]]
        if options["joint_offsets"] == "none":
            self.offset.fill(0)

    def reset(self):
        super().reset()
        self.anchor = None
        self.paths = {}
        self.waypoint = 0
        self.seated_ticks = 0

    def _jaw_target(self, arm, previous, measured, close):
        if self.anchor is not None and arm not in self.paths:
            return self.anchor[arm, 5]
        return super()._jaw_target(arm, previous, measured, close)

    def _row(self, observation, degrees, q):
        if self.anchor is None:
            row = super()._row(observation, degrees, q)
            closing = np.flatnonzero(row[:, 5] > 0)
            if self.mode != "close_lift" or not len(closing):
                return row
            self.anchor = q.copy()
            for arm in closing:
                self.paths[arm] = plan_ascent(q[arm], 70, (self.lo, self.hi, self.slew))
            print(f"MT first CLOSE at tick {self.step}, lifting {', '.join(self.sides[i] for i in closing)}",
                  flush=True)
        row = self.anchor.copy()
        row[:, 5] = -1
        if self.previous is not None and all(self.previous[i, 5] <= self.gripper.max_hold_pct
                                             for i in self.paths):
            self.seated_ticks += 1
        if self.seated_ticks >= 9 and all(
            np.max(abs(q[i, :5] - path[self.waypoint, :5])) <= 3 for i, path in self.paths.items()
        ):
            self.waypoint = min(self.waypoint + 1, len(next(iter(self.paths.values()))) - 1)
        for arm, path in self.paths.items():
            row[arm, :5] = path[self.waypoint, :5]
            row[arm, 5] = 1
        return row
