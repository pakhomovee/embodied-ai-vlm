"""Streaming trainer for Qwen3-VL-8B on one GPU (shareddoc.md sections 5, 6 and 8).

- ZeRO-Offload: the GPU holds only the bf16 compute weights. The float32 master weights, the float32 gradient sum and
  the AdamW moments live in CPU RAM. Each parameter's gradient is copied to pinned CPU memory (side CUDA stream) as soon
  as backward produces it and is summed there by a worker thread, so GPU memory never holds more than a few layers'
  gradients. The optimizer step is the fused CPU AdamW; the new weights are copied back to the GPU in bf16.
- A game is trained block by block (a few consecutive rounds). Its carry (the keys/values that later rounds can still
  see) stays in CPU RAM; each attention layer copies in only its own slice while it runs (and again when backward
  recomputes it), and each piece's new keys/values are merged into it in CPU RAM after its backward.
- Phase 1 credit: each round's advantage is its own reward (no baseline, no critic). A block whose rounds all have a
  zero advantage runs forward only (to extend the carry). Otherwise one forward with round-level truncation (a round's
  gradient flows only through its own tokens) and one backward.
- Loss: REINFORCE with Score Centering against the sampler's top-k log-probabilities, normalized by the number of
  sampled tokens in the whole step, with PPO's clipped importance weight for tokens sampled by older weights
  (token_terms_ppo; clip=0 gives the plain trainer.token_terms loss).
- A game's earlier rounds can be supplied as recorded blocks (rebuild_game): they run forward only and give the carry,
  so the trainer can take a game it did not follow from the start (after a restart, or a replayed trajectory).
- Rollout reuse: a batch of blocks can be trained in several passes with an optimizer step after each. Only the last
  pass extends the games' streams and carries; earlier passes work on copies and skip a block's trailing pieces that
  have no loss.
"""
import copy
import ctypes
import json
import os
import queue
import shutil
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .qwen35.chunked import Carry, Stream, apply_pending, forward_chunk
from .qwen35.tokens import Chat, positions
from .qwen3vl.model import Qwen3VL
from .trainer import EPS, token_terms

DUAL_CLIP = 3.0


def token_terms_ppo(model, hidden, targets, samp_logp, topk_ids, topk_logp, adv, clip):
    """token_terms with PPO's clipped importance weight, for tokens sampled by older weights.

    Each token's term is weighted by ratio = p_trainer / p_sampler of the sampled token (no gradient through it), and
    dropped when the ratio has left [1 - clip, 1 + clip] in the direction the advantage pushes (PPO's clipped
    objective); with a negative advantage the weight is also capped at DUAL_CLIP (dual-clip PPO). Returns
    (loss, entropy sum, |log-prob diff| sum, clipped token count).
    """
    logits = model.logits(hidden).float()
    lp = torch.log_softmax(logits, -1)
    lp_y = lp.gather(1, targets[:, None])[:, 0]
    lp_h = lp.gather(1, topk_ids)
    q_h = topk_logp.float().exp()
    p_h = lp_h.exp()
    rho = (1 - q_h.sum(-1)).clamp(min=EPS) / (1 - p_h.sum(-1)).clamp(min=EPS)
    resid = (q_h - rho[:, None] * p_h).detach()
    corr = (resid * lp_h).sum(-1)
    with torch.no_grad():
        ratio = (lp_y - samp_logp).exp()
        out = ((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip))
        weight = torch.where(adv < 0, ratio.clamp(max=DUAL_CLIP), ratio) * ~out
        entropy = -(lp.exp() * lp).sum(-1).sum()
        diff = (lp_y - samp_logp).abs().sum()
    loss = -(adv * weight * (lp_y - corr)).sum()
    return loss, entropy, diff, (out & (adv != 0)).sum()


def write_safetensors(path, names, tensors):
    """The safetensors format written tensor by tensor (safetensors.torch.save_file first copies every tensor into
    one bytes object: 17.5 GB more RAM per export)."""
    dtypes = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float16: "F16"}
    header, offset = {}, 0
    for name, t in zip(names, tensors):
        n = t.numel() * t.element_size()
        header[name] = dict(dtype=dtypes[t.dtype], shape=list(t.shape), data_offsets=[offset, offset + n])
        offset += n
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(len(blob).to_bytes(8, "little"))
        f.write(blob)
        for t in tensors:
            f.write(memoryview(t.contiguous().view(-1).view(torch.uint8).numpy()))


def malloc_trim():
    """Hand freed heap memory back to the system (carry merges free and allocate many tensors every block)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


class GradOffload:
    """Moves every gradient to CPU RAM as soon as backward produces it and adds it into float32 `sums`."""

    def __init__(self, params, sums):
        self.params, self.sums = params, sums
        total = sum(p.numel() for p in params)
        # Pinned by registering an ordinary allocation: pin_memory=True goes through the caching host allocator, which
        # rounds 17.5 GB up to 32 GB.
        flat = torch.empty(total, dtype=params[0].dtype)
        nbytes = flat.numel() * flat.element_size()
        if int(torch.cuda.cudart().cudaHostRegister(flat.data_ptr(), nbytes, 0)) != 0 or not flat.is_pinned():
            flat = torch.empty(total, dtype=params[0].dtype, pin_memory=True)
        self.bufs, offset = [], 0
        for p in params:
            self.bufs.append(flat[offset:offset + p.numel()].view_as(p))
            offset += p.numel()
        # fp32 += bf16 runs at ~2 GiB/s with eager type promotion on this CPU, ~18 GiB/s by converting into a
        # preallocated fp32 buffer first (scripts/bench_cpu_add.py). A torch.compile'd fused add is faster alone but
        # slowed the backward ~3x in the trainer (it seems to hold the GIL the gradient hooks need).
        self.scratch = torch.zeros(max(p.numel() for p in params))
        self.ready = [threading.Event() for _ in params]
        for e in self.ready:
            e.set()
        self.side = torch.cuda.Stream(params[0].device)
        self.jobs = queue.Queue()
        self.enabled = True
        self.times = dict(hook_wait=0.0, cpu_add=0.0, bytes=0)
        threading.Thread(target=self._work, daemon=True).start()
        for i, p in enumerate(params):
            p.register_post_accumulate_grad_hook(lambda p, i=i: self._hook(i, p))

    def _hook(self, i, p):
        if not self.enabled:
            return
        t0 = time.perf_counter()
        self.ready[i].wait()  # the previous gradient of this parameter has left its staging buffer
        self.times["hook_wait"] += time.perf_counter() - t0
        self.ready[i].clear()
        g, p.grad = p.grad, None
        self.side.wait_stream(torch.cuda.current_stream(g.device))
        with torch.cuda.stream(self.side):
            self.bufs[i].copy_(g, non_blocking=True)
            done = torch.cuda.Event()
            done.record(self.side)
        g.record_stream(self.side)
        self.jobs.put((i, done))

    def _work(self):
        while True:
            i, done = self.jobs.get()
            done.synchronize()
            t0 = time.perf_counter()
            tmp = self.scratch[:self.bufs[i].numel()].view_as(self.bufs[i])
            tmp.copy_(self.bufs[i])
            self.ready[i].set()  # the staging buffer is free once copied
            self.sums[i].add_(tmp)
            self.times["cpu_add"] += time.perf_counter() - t0
            self.times["bytes"] += self.bufs[i].numel() * self.bufs[i].element_size()
            self.jobs.task_done()

    def flush(self):
        self.jobs.join()


@dataclass
class Game:
    """The trainer's view of one live game: its token stream so far and its carry (CPU RAM between blocks)."""
    gid: str
    sys_len: int = 0
    grid_hw: tuple = None
    window_rounds: int = None
    image_pad: int = None
    ids: list = field(default_factory=list)
    round_start: list = field(default_factory=list)   # stream index where each round starts (+ the stream end)
    window: list = field(default_factory=list)
    carry: Carry = None
    rounds_trained: int = 0


class StreamTrainer:
    def __init__(self, model_dir, device="cuda", lr=1e-5, weight_decay=0.01, betas=(0.9, 0.999), grad_clip=1.0,
                 slice_tokens=512, chunk_tokens=4096, dtype=torch.bfloat16, num_layers=None, clip=0.2):
        """`dtype` / `num_layers` (float32, a few layers) only for exact checks. `clip` = PPO clip range
        (token_terms_ppo); 0 = the plain Score Centering loss."""
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.model = Qwen3VL.load(model_dir, self.device, dtype=dtype, num_layers=num_layers)
        self.model.train()
        self.chat = Chat(model_dir)
        self.names = [n for n, _ in self.model.named_parameters()]
        self.params = [p for _, p in self.model.named_parameters()]
        self.master = [p.detach().float().cpu() for p in self.params]
        self.sums = [torch.zeros_like(m) for m in self.master]
        for m, s in zip(self.master, self.sums):
            m.grad = s
        self.opt = torch.optim.AdamW(self.master, lr=lr, betas=betas, weight_decay=weight_decay, eps=1e-8, fused=True)
        self.offload = GradOffload(self.params, self.sums)
        self.grad_clip, self.slice_tokens, self.chunk_tokens = grad_clip, slice_tokens, chunk_tokens
        self.clip = clip
        self.version = 0
        self.games = {}
        self.profile = False   # synchronize at phase boundaries and add up phase times in self.times
        self.times = {}
        self.publisher, self.wbufs = None, None
        self.checkpointer = None

    def _mark(self, name, t0):
        if not self.profile:
            return t0
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        self.times[name] = self.times.get(name, 0.0) + t1 - t0
        return t1

    # ------------------------------------------------------------------ data

    def add_block(self, rec, commit=True):
        """Append an engine block record (engine._record with from_round) to its game; returns (game, ra, rb).

        With commit=False the trainer's game is left as it was and a copy is extended instead.
        """
        g = self.games.get(rec["gid"])
        if g is None:
            g = Game(gid=rec["gid"], sys_len=rec["sys_len"], grid_hw=tuple(rec["grid_hw"]),
                     window_rounds=rec["window_rounds"], image_pad=rec["image_pad"])
            if commit:
                self.games[rec["gid"]] = g
        elif not commit:
            g = replace(g, ids=list(g.ids), round_start=list(g.round_start), window=list(g.window))
        ra = rec["from_round"]
        if ra != len(g.window):
            raise ValueError(f"game {g.gid}: block starts at round {ra}, trainer is at round {len(g.window)}")
        g.ids.extend(rec["ids"].tolist())
        starts = rec["round_start"].tolist()      # global stream indices: rounds ra..rb-1, then the end
        g.round_start = g.round_start[:-1] + starts if g.round_start else starts
        g.window.extend(rec["window"].tolist())
        return g, ra, len(g.window)

    def stream(self, g):
        ids = torch.tensor(g.ids, dtype=torch.long)
        pos, _ = positions(ids, g.image_pad, g.grid_hw)
        dev = self.device
        return Stream(ids=ids.to(dev), pos=pos.to(dev), round_start=torch.tensor(g.round_start, device=dev),
                      window=torch.tensor(g.window, device=dev), window_rounds=g.window_rounds)

    # ------------------------------------------------------------------ training

    def rebuild_game(self, gid, recs):
        """Bring game `gid` to the end of `recs` (its next recorded blocks, in order) by running them forward only.
        Returns (rounds, stream tokens) processed."""
        rounds = tokens = 0
        for rec in recs:
            st = self.block(dict(rec, gid=gid), [0.0] * len(rec["forced"]), 1, final=True, measure=False)
            rounds += len(rec["forced"])
            tokens += st["tokens"]
        return rounds, tokens

    def block(self, rec, round_adv, norm, final=True, measure=True):
        """Train (or only forward) one block. `round_adv` [rounds in block]; `norm` = sampled tokens in the step.

        final=False is a rollout-reuse pass before the last one: the game's stream and carry stay as they were, and
        pieces after the last one with a non-zero advantage are skipped (they would only extend the carry).
        measure=False skips the per-token statistics of pieces without loss (a forward-only rebuild).
        Returns stats: tokens, sampled, seen (sampled tokens processed), trained (sampled tokens with a non-zero
        advantage), entropy, logp_diff, loss.
        """
        m, dev = self.model, self.device
        if not final and not any(float(x) != 0 for x in round_adv):
            return dict(tokens=0, sampled=0, seen=0, trained=0, entropy=0.0, logp_diff=0.0, loss=0.0, clipped=0)
        if self.profile:
            torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        g, ra, rb = self.add_block(rec, commit=final)
        stream = self.stream(g)
        # The carry stays in CPU RAM; forward_chunk brings one layer's slice at a time to the GPU. apply_pending
        # replaces the carry's tensors rather than writing into them, so a shallow copy leaves the game's carry intact.
        carry = copy.copy(g.carry) if g.carry is not None else Carry()
        a = 0 if ra == 0 else g.round_start[ra]
        sampled = rec["sampled"].to(dev)
        idx = torch.nonzero(sampled).squeeze(1) + a            # stream indices of the block's sampled tokens
        rounds = torch.searchsorted(stream.round_start, idx, right=True) - 1 - ra
        round_adv = torch.as_tensor(round_adv, dtype=torch.float32, device=dev)
        adv = round_adv[rounds]
        images = [self.chat.image(png) for png in rec["pngs"]]
        targets = stream.ids[idx]
        samp_logp = rec["logp"].to(dev)
        topk_ids, topk_logp = rec["topk_ids"].to(dev).long(), rec["topk_logp"].to(dev)
        st = dict(tokens=0, sampled=len(idx), seen=0, trained=int((adv != 0).sum()), entropy=0.0, logp_diff=0.0,
                  loss=0.0, clipped=0)
        terms = (lambda *a: token_terms_ppo(*a, self.clip)) if self.clip else (
            lambda *a: token_terms(*a)[:3] + (torch.zeros((), device=dev),))
        t = self._mark("prepare", t)
        # Pieces of whole rounds (long thinking makes blocks large). With round-level truncation, pieces give exactly
        # the gradient of one chunk, and a piece whose rounds all have a zero advantage needs no backward.
        pieces = self._pieces(g, ra, rb)
        if not final:
            has_loss = [bool((round_adv[ca - ra:cb - ra] != 0).any()) for ca, cb in pieces]
            pieces = pieces[:max((n + 1 for n, h in enumerate(has_loss) if h), default=0)]
        for n_piece, (ca, cb) in enumerate(pieces):
            lo = 0 if ca == 0 else g.round_start[ca]
            s0, s1 = (int(torch.searchsorted(idx, torch.tensor(v, device=dev))) for v in (lo, g.round_start[cb]))
            st["seen"] += s1 - s0
            train = bool((round_adv[ca - ra:cb - ra] != 0).any())
            pix = torch.cat([images[r - ra][0] for r in range(ca, cb)]).to(dev)
            grid = torch.cat([images[r - ra][1] for r in range(ca, cb)]).to(dev)
            with torch.enable_grad() if train else torch.no_grad():
                emb = m.image_embeds(pix, grid, grad_ckpt=train)
                hidden, a0 = forward_chunk(m, stream, carry, ca, cb, emb, grad_ckpt=train, truncate_rounds=train,
                                           update_carry=False)
                t = self._mark("forward", t)
                st["tokens"] += hidden.shape[0]
                total = 0.0
                for j0 in range(s0, s1 if train or measure else s0, self.slice_tokens):
                    j1 = min(s1, j0 + self.slice_tokens)
                    args = (hidden[idx[j0:j1] - 1 - a0], targets[j0:j1], samp_logp[j0:j1], topk_ids[j0:j1],
                            topk_logp[j0:j1], adv[j0:j1])
                    if train:
                        loss, ent, diff, clipped = checkpoint(terms, m, *args, use_reentrant=False)
                        total = total + loss / norm
                    else:
                        loss, ent, diff, clipped = terms(m, *args)
                    st["entropy"] += float(ent)
                    st["logp_diff"] += float(diff)
                    st["clipped"] += int(clipped)
                t = self._mark("loss_forward", t)
                if train and torch.is_tensor(total):
                    total.backward()
                    st["loss"] += float(total.detach())
                    t = self._mark("backward", t)
            del hidden, emb, total
            # Merge the piece's keys/values into the CPU carry only now that backward no longer needs the old one.
            # (Blocking copies on purpose: non_blocking device-to-host copies land in pinned memory, whose cache
            # rounds sizes up and never shrinks; 32 games' carries once grew it to ~200 GB.)
            if final or n_piece < len(pieces) - 1:
                apply_pending(carry, device="cpu")
            else:
                carry.pending = None
        if final:
            g.carry = carry
            g.rounds_trained = rb
        self._mark("carry_out", t)
        return st

    def _pieces(self, g, ra, rb):
        """Split rounds [ra, rb) into runs of whole rounds of at most chunk_tokens tokens (at least one round each)."""
        pieces, start = [], ra
        for r in range(ra + 1, rb + 1):
            lo = 0 if start == 0 else g.round_start[start]
            if r == rb or g.round_start[r + 1] - lo > self.chunk_tokens:
                pieces.append((start, r))
                start = r
        return pieces

    def end_game(self, gid):
        self.games.pop(gid, None)

    def position(self, gid):
        """Rounds of game `gid` the trainer holds (0 if it holds none)."""
        g = self.games.get(gid)
        return len(g.window) if g is not None else 0

    def step(self):
        """Clip, CPU AdamW on the float32 master weights, copy back to the GPU in bf16. Returns the gradient norm."""
        self.offload.flush()
        torch.cuda.synchronize(self.device)
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(s) for s in self.sums]))
        scale = self.grad_clip / (float(norm) + 1e-6)
        if scale < 1:
            for s in self.sums:
                s.mul_(scale)
        self.join_checkpoint()  # the checkpoint writer reads the master weights and moments this step changes
        self.opt.step()
        for s in self.sums:
            s.zero_()
        with torch.no_grad():
            for p, m, buf in zip(self.params, self.master, self.offload.bufs):
                buf.copy_(m)
                p.copy_(buf, non_blocking=True)
        torch.cuda.synchronize(self.device)
        self.version += 1
        return float(norm)

    def export(self, directory, keep=2):
        """Write the bf16 weights for the engines (from the pinned copies made by step()); returns the path."""
        return self._write(directory, self.offload.bufs, self.version, keep)

    def publish(self, directory, push, keep=1):
        """Export and `push(path, version)` in a background thread, overlapping the next step.

        The weights are first copied out of the pinned buffers, which the next backward reuses for gradients.
        """
        if self.publisher is not None:
            self.publisher.join()
        if self.wbufs is None:
            self.wbufs = [torch.empty_like(b, device="cpu") for b in self.offload.bufs]
        for w, b in zip(self.wbufs, self.offload.bufs):
            w.copy_(b)
        version = self.version

        def run():
            push(self._write(directory, self.wbufs, version, keep), version)

        self.publisher = threading.Thread(target=run, daemon=True)
        self.publisher.start()

    def _write(self, directory, tensors, version, keep):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"weights_v{version}.safetensors"
        tmp = path.with_suffix(".tmp")
        write_safetensors(tmp, self.names, tensors)
        tmp.replace(path)
        for old in directory.glob("weights_v*.safetensors"):
            if int(old.stem.split("_v")[1]) <= version - keep:
                old.unlink(missing_ok=True)
        return path

    def save_checkpoint(self, directory):
        """Write fp32 master weights and bf16 AdamW moments (~70 GB) to <directory>/latest in a background thread.

        Tensors are written one at a time into one file (no full copy in RAM); step() waits for the writer before it
        changes them. The new checkpoint replaces the old one only when complete.
        """
        self.join_checkpoint()
        directory = Path(directory)
        version = self.version

        directory.mkdir(parents=True, exist_ok=True)
        latest = directory / "latest"
        tmp = directory / "writing"

        def run():
            try:
                write()
            except OSError as exc:
                print(f"checkpoint v{version} skipped: {exc}", flush=True)

        def write():
            if tmp.exists():
                if not (latest / "index.json").is_file():
                    raise OSError("staging directory exists without a committed latest checkpoint")
                shutil.rmtree(tmp)
            # Master weights are fp32; either AdamW moment is serialized in bf16.
            payload = sum(m.numel() * m.element_size() + sum(
                2 * t.numel() for k, t in self.opt.state.get(m, {}).items()
                if k in ("exp_avg", "exp_avg_sq")) for m in self.master)
            reserve = 12 * 2**30
            free = shutil.disk_usage(directory).free
            if free < payload + reserve:
                print(f"checkpoint v{version} skipped: {free / 2**30:.1f} GiB free, "
                      f"need {payload / 2**30:.1f} GiB plus 12 GiB reserve", flush=True)
                return
            tmp.mkdir()
            try:
                write_files(payload)
            except Exception:
                shutil.rmtree(tmp, ignore_errors=True)
                raise

            sync_directory(tmp)
            if latest.exists():
                # Linux RENAME_EXCHANGE keeps latest addressable across the entire rotation.
                libc = ctypes.CDLL(None, use_errno=True)
                if libc.renameat2(-100, os.fsencode(tmp), -100, os.fsencode(latest), 2):
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))
            else:
                tmp.replace(latest)
            # Make the replacement durable before recycling the displaced generation.
            sync_directory(directory)
            if tmp.exists():
                shutil.rmtree(tmp)
            print(f"checkpoint v{version} written ({payload / 2**30:.0f} GiB)", flush=True)

        def sync_directory(path):
            fd = os.open(path, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

        def write_files(payload):
            index, offset = [], 0
            with open(tmp / "data.bin", "wb") as f:
                os.posix_fallocate(f.fileno(), 0, payload)
                for name, m in zip(self.names, self.master):
                    st = self.opt.state.get(m, {})
                    for kind, t in (("master", m), ("exp_avg", st.get("exp_avg")), ("exp_avg_sq", st.get("exp_avg_sq"))):
                        if t is None:
                            continue
                        data = (t if kind == "master" else t.to(torch.bfloat16)).contiguous()
                        raw = data.view(torch.uint8).numpy() if data.dtype == torch.bfloat16 else data.numpy()
                        f.write(memoryview(raw).cast("B"))
                        index.append(dict(name=name, kind=kind, dtype=str(data.dtype).split(".")[1],
                                          shape=list(data.shape), offset=offset, bytes=data.numel() * data.element_size()))
                        offset += data.numel() * data.element_size()
                    if "step" in st:
                        index.append(dict(name=name, kind="step", value=float(st["step"])))
                if f.tell() != payload:
                    raise OSError("checkpoint size differs from reserved payload")
                f.flush()
                os.fsync(f.fileno())
            with (tmp / "index.json").open("w") as f:
                json.dump(dict(version=version, tensors=index), f)
                f.flush()
                os.fsync(f.fileno())
        self.checkpointer = threading.Thread(target=run, daemon=True)
        self.checkpointer.start()

    def join_checkpoint(self):
        if self.checkpointer is not None:
            self.checkpointer.join()
            self.checkpointer = None

    def load_checkpoint(self, directory):
        """Load <directory>/latest (save_checkpoint's format) into the master weights, AdamW and the GPU weights."""
        latest = Path(directory) / "latest"
        meta = json.loads((latest / "index.json").read_text())
        by_name = dict(zip(self.names, self.master))
        data = np.memmap(latest / "data.bin", dtype=np.uint8, mode="r")
        for e in meta["tensors"]:
            m = by_name[e["name"]]
            if e["kind"] == "step":
                self.opt.state[m]["step"] = torch.tensor(e["value"], dtype=torch.float32)
                continue
            raw = torch.from_numpy(np.array(data[e["offset"]:e["offset"] + e["bytes"]]))
            t = raw.view(getattr(torch, e["dtype"])).view(e["shape"]).float()
            if e["kind"] == "master":
                m.copy_(t)
            else:
                self.opt.state[m][e["kind"]] = t
        self.version = meta["version"]
        with torch.no_grad():
            for p, m, buf in zip(self.params, self.master, self.offload.bufs):
                buf.copy_(m)
                p.copy_(buf, non_blocking=True)
        torch.cuda.synchronize(self.device)
