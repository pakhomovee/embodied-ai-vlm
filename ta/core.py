"""Causal TA indices shared by training, replay and rollout."""

from dataclasses import dataclass, field

MODEL = "OpenGVLab/InternVL2_5-1B"
REV = "9d423ea1ae9f893897ee3f7493141073f5afcf22"
DOJO = "6abed3299d66c7050bd005483779b909c7a2a8ce"
ACTIONS = "NOOP LEFT RIGHT UP DOWN DO SLEEP PLACE_STONE PLACE_TABLE PLACE_FURNACE PLACE_PLANT MAKE_WOOD_PICKAXE MAKE_STONE_PICKAXE MAKE_IRON_PICKAXE MAKE_WOOD_SWORD MAKE_STONE_SWORD MAKE_IRON_SWORD".split()
GOALS = ["survive", "gather resources", "make a wooden pickaxe", "make a stone pickaxe"]
PLANS = [
    "",
    "",
    "collect wood, place a table if needed, craft a wooden pickaxe",
    "make a wooden pickaxe, mine stone, return to the table, craft a stone pickaxe",
]


@dataclass
class Stream:
    t: int = 0
    prefix: list = field(default_factory=list)
    previous: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    horizon: int = 8

    def view(self):
        frames = [i if i >= 0 else None for i in range(self.t - 2, self.t + 1)]
        return dict(
            t=self.t,
            k=len(self.prefix),
            frames=frames,
            valid=[i is not None for i in frames],
            previous_action=self.actions[-1][1] if self.actions else 0,
            prefix=self.prefix.copy(),
            previous=self.previous.copy(),
            actions=self.actions.copy(),
        )

    def advance(self, token, action, eos):
        assert 0 <= action < len(ACTIONS)
        boundary = None
        if token is not None:
            self.prefix.append(token)
            boundary = (
                "eos"
                if token == eos
                else "H"
                if len(self.prefix) == self.horizon
                else None
            )
            if boundary:
                self.previous = (self.previous + [self.prefix.copy()])[-2:]
                self.prefix.clear()
        self.actions = (self.actions + [(self.t, action)])[-8:]
        self.t += 1
        return boundary
