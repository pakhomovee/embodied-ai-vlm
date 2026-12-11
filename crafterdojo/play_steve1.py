#!/usr/bin/env python3
"""Interactive CrafterSteve-1 player."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from time import monotonic
import traceback
from types import SimpleNamespace


def configure_runtime():
    script = Path(__file__).resolve()
    upstream = script.parent / "upstream"
    venv = upstream / ".venv"
    python = venv / "bin" / "python"
    if not python.is_file():
        raise SystemExit(f"Missing local Python environment at {venv}. See INSTALLATION.md.")
    os.chdir(upstream)
    os.environ.update(
        HF_HOME=str(venv / "huggingface"),
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="2",
        TORCH_COMPILE_DISABLE="1",
    )
    if Path(sys.prefix).resolve() != venv.resolve():
        os.execv(str(python), [str(python), str(script)])


if __name__ == "__main__":
    configure_runtime()

import pygame


class Game:
    """Run the policy and environment on the same worker thread."""

    def load(self):
        import jax
        import torch
        from hydra import compose, initialize
        from crafterdojo.env.craftax import craftax_classic_pixels_main
        from crafterdojo.runner.steve1.eval import programmatic_eval_text_build

        jax.config.update("jax_platform_name", "cpu")
        with initialize(config_path="upstream/config", version_base=None):
            config = compose("main", overrides=["runner=steve1/bc", "env=craftax_pixels"])

        def make_env(episode_id):
            return craftax_classic_pixels_main(
                config.env, logdir="", train=True, fabric=None, episode_id=episode_id
            )

        with torch.no_grad():
            resources = programmatic_eval_text_build(
                config.runner, make_env, SimpleNamespace(device=torch.device("cpu"))
            )
        self.agent = resources["agent"]
        self.env = resources["env"]
        self.torch = torch
        return config.runner.eval.instruction, self.reset()

    def reset(self):
        self.agent.reset()
        self.obs, _ = self.env.reset()
        return self.obs["img"]

    def set_instruction(self, instruction):
        with self.torch.no_grad():
            self.agent.set_goal(instruction)
        return instruction

    def step(self):
        with self.torch.no_grad():
            action = self.agent.get_action(self.obs)
        self.obs, _, done, info = self.env.step(action)
        return self.obs["img"], done, info


class Player:
    def __init__(self, worker):
        self.game = Game()
        self.worker = worker
        self.job = worker.submit(self.game.load)
        self.operation = "load"
        self.frame = None
        self.instruction = ""
        self.draft = ""
        self.pending = deque()
        self.reset_requested = False
        self.paused = True
        self.done = False
        self.episode = 1
        self.steps = 0
        self.next_step = 0
        self.error = ""

    def handle_event(self, event):
        if event.type == pygame.TEXTINPUT:
            self.draft += event.text
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_BACKSPACE:
                self.draft = self.draft[:-1]
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.draft.strip():
                self.pending.append(self.draft.strip())
                self.draft = ""
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for label, rect in BUTTONS.items():
                if not rect.collidepoint(event.pos):
                    continue
                if label == "Pause":
                    self.paused = True
                elif label == "Resume":
                    self.paused = False
                elif self.frame is not None:
                    self.reset_requested = True

    def update(self):
        now = monotonic()
        if self.job is not None:
            if not self.job.done():
                return
            try:
                result = self.job.result()
                if self.operation == "load":
                    self.instruction, self.frame = result
                elif self.operation == "instruction":
                    self.instruction = result
                elif self.operation == "reset":
                    self.frame = result
                    self.episode += 1
                    self.steps = 0
                    self.done = False
                else:
                    self.frame, self.done, _ = result
                    self.steps += 1
            except Exception as exc:
                self.error = str(exc) or type(exc).__name__
                self.paused = True
                traceback.print_exc()
            self.job = None

        if self.frame is None:
            return
        if self.reset_requested:
            self.reset_requested = False
            self.start("reset", self.game.reset)
        elif self.pending:
            self.start("instruction", self.game.set_instruction, self.pending.popleft())
        elif not self.paused and not self.done and now >= self.next_step:
            self.next_step = now + 0.125
            self.start("step", self.game.step)

    def start(self, operation, function, *args):
        self.error = ""
        self.operation = operation
        self.job = self.worker.submit(function, *args)

    def draw(self, screen, font):
        screen.fill("#19212a")

        def write(value, x, y, width=544, tail=False):
            text = font.render(value, True, "#f2f5f8")
            offset = max(0, text.get_width() - width) if tail else 0
            screen.blit(text, (x, y), (offset, 0, width, text.get_height()))

        pygame.draw.rect(screen, "#10151b", (64, 12, 432, 432))
        if self.frame is not None:
            pixels = pygame.surfarray.make_surface(self.frame.swapaxes(0, 1))
            screen.blit(pygame.transform.scale(pixels, (432, 432)), (64, 12))

        if self.error:
            status = self.error
        elif self.frame is None:
            status = "Loading Craftax and Steve-1…"
        elif self.operation == "instruction" and self.job is not None:
            status = "Applying instruction…"
        elif self.done:
            status = "Episode ended. Reset to play again."
        else:
            status = "Paused" if self.paused else "Running"
        write(f"Episode {self.episode}  ·  Step {self.steps}  ·  {status}", 8, 458)
        write(f"Active instruction · {self.instruction or '—'}", 8, 484)
        pygame.draw.rect(screen, "#0e1822", INPUT)
        pygame.draw.rect(screen, "#7fb5e5", INPUT, width=1)
        write(self.draft or "Type an instruction and press Enter", 17, 521, 526, tail=True)
        for label, rect in BUTTONS.items():
            pygame.draw.rect(screen, "#325675", rect, border_radius=4)
            write(label, rect.x + 12, rect.y + 8, rect.width - 12)


INPUT = pygame.Rect(8, 512, 544, 38)
BUTTONS = {
    label: pygame.Rect(8 + 100 * index, 561, 92, 36)
    for index, label in enumerate(("Pause", "Resume", "Reset"))
}


def main():
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((560, 608))
    pygame.display.set_caption("CrafterSteve-1 · Craftax-Classic")
    pygame.key.start_text_input()
    pygame.key.set_text_input_rect(INPUT)
    pygame.key.set_repeat(350, 40)
    font = pygame.font.Font(None, 23)
    clock = pygame.time.Clock()
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            player = Player(worker)
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.display.quit()
                        return
                    player.handle_event(event)
                player.update()
                player.draw(screen, font)
                pygame.display.flip()
                clock.tick(60)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
