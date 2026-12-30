"""Uniform five-step policy switching on the observations of the actual rollout."""

from collections import deque
from contextlib import nullcontext

import numpy as np
import torch

from so101.expert.sampling import STRIDE


class EnsemblePolicy:
    """Keep raw history per simulator. Only the selected member encodes it."""

    def __init__(self, models, seed, *, graphs=True, member=None):
        if len(models) != 3:
            raise ValueError("Expected three policies")
        if member is not None and member not in range(len(models)):
            raise ValueError("Invalid ensemble member")
        self.member = member
        self.models = [model.eval() for model in models]
        self.seed = seed
        self.device = next(models[0].parameters()).device
        self.cuda = self.device.type == "cuda"
        self.stream = torch.cuda.Stream(priority=-1) if self.cuda else None
        self.graphs = {}
        self.history = {}
        self.choices = {}
        self.rng = {}
        self.counts = {}
        if self.cuda:
            self.stream.wait_stream(torch.cuda.current_stream())
            if graphs:
                with torch.cuda.stream(self.stream), torch.inference_mode(), self._precision():
                    for m, model in enumerate(self.models):
                        if self.member is not None and m != self.member:
                            continue
                        for arms in (1, 2):
                            args = (
                                torch.zeros((1, 4, arms+1, 144, 192, 3), dtype=torch.uint8, device=self.device),
                                torch.zeros((1, 4, arms, 7), device=self.device),
                                torch.zeros(1, dtype=torch.long, device=self.device),
                            )
                            for _ in range(3):
                                self._infer(model, *args)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, stream=self.stream):
                                out = self._infer(model, *args)
                            self.graphs[m, arms] = graph, args, out

    def _precision(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda, cache_enabled=False)

    @staticmethod
    def _infer(model, frames, states, task):
        return model.decode(model.images(frames), states, task, aux=False)[:, :STRIDE]

    def start_episode(self, slot, seed):
        # Simulator scheduling must have no effect on the sequence of choices.
        self.rng[slot] = np.random.default_rng([self.seed, seed, 713])
        self.choices[slot] = []
        self.history.pop(slot, None)

    @torch.inference_mode()
    def __call__(self, requests):
        self.counts[len(requests)] = self.counts.get(len(requests), 0) + 1
        scope = torch.cuda.stream(self.stream) if self.cuda else nullcontext()
        with scope, self._precision():
            slots, tasks, steps, rgb, states = zip(*requests, strict=True)
            frames = torch.as_tensor(np.stack(rgb), device=self.device)
            feedback = torch.as_tensor(np.stack(states), device=self.device)
            tasks = torch.as_tensor(tasks, device=self.device)
            plans = []
            for i, slot in enumerate(slots):
                if steps[i] != STRIDE * len(self.choices[slot]):
                    raise ValueError("Missing or repeated ensemble decision")
                m = self.member
                if m is None:
                    m = int(self.rng[slot].integers(len(self.models)))
                self.choices[slot].append(m)
                if steps[i] == 0:
                    self.history[slot] = (deque([frames[i]]*3, 4), deque([feedback[i]]*3, 4))
                images, q = self.history[slot]
                images.append(frames[i])
                q.append(feedback[i])
                inputs = (torch.stack(tuple(images))[None], torch.stack(tuple(q))[None], tasks[i:i+1])
                if self.graphs:
                    graph, args, out = self.graphs[m, len(states[i])]
                    for dst, src in zip(args, inputs, strict=True):
                        dst.copy_(src)
                    graph.replay()
                    # The next request may reuse this member's output storage.
                    plans.append(out.clone())
                else:
                    plans.append(self._infer(self.models[m], *inputs))
            return torch.cat(plans).cpu().numpy()
