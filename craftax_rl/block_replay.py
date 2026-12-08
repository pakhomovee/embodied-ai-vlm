"""Viewer-compatible episode records independent of disposable training blocks."""
import json
import time
from pathlib import Path


class EpisodeReplay:
    def __init__(self, root, lane, episode, seed, system):
        self.directory = Path(root) / f'episode-{episode:06d}-lane-{lane:03d}'
        (self.directory / 'frames').mkdir(parents=True)
        self.meta = dict(seed=seed, rollout=lane, model='qwen3.5-0.8b-engine',
                         algorithm='block-a2c-gae', system=system, status='running',
                         profile=dict(image_stream=False, keep_history_thinking=False, window_rounds=1),
                         started=time.time(), steps=0, episode_return=0., penalty_total=0.,
                         rl_return=0., achievements=[], end_reason=None)
        self.save()

    def save(self):
        tmp = self.directory / 'meta.json.tmp'
        tmp.write_text(json.dumps(self.meta, indent=2))
        tmp.replace(self.directory / 'meta.json')

    def live(self, png, user_text, stats, inventory, content='', reasoning='', tokens=0, started=None):
        frame = f"{self.meta['steps']:06d}.png"
        (self.directory / 'frames' / frame).write_bytes(png)
        row = dict(step=self.meta['steps'], frame=frame, user_text=user_text, stats=stats,
                   inventory=inventory, content=content, reasoning=reasoning, tokens=tokens,
                   started=started or time.time())
        tmp = self.directory / 'live.json.tmp'
        tmp.write_text(json.dumps(row)); tmp.replace(self.directory / 'live.json')

    def append(self, png, after_png, row, achievements, after_stats, after_inventory):
        step = self.meta['steps']
        frame = f'{step:06d}.png'
        (self.directory / 'frames' / frame).write_bytes(png)
        final = f'{step+1:06d}.png'
        (self.directory / 'frames' / final).write_bytes(after_png)
        with (self.directory / 'steps.jsonl').open('a') as f:
            f.write(json.dumps(row | dict(step=step, frame=frame)) + '\n')
        (self.directory / 'live.json').unlink(missing_ok=True)
        self.meta.update(steps=step+1, episode_return=row['episode_return'],
                         penalty_total=self.meta['penalty_total']+row['penalty'],
                         achievements=achievements, version=row['version'], final_frame=final,
                         final_stats=after_stats, final_inventory=after_inventory)
        self.meta['rl_return'] = self.meta['episode_return'] + self.meta['penalty_total']
        self.save()

    def finish(self, reason):
        (self.directory / 'live.json').unlink(missing_ok=True)
        self.meta.update(status='finished', end_reason=reason, finished=time.time())
        self.save()
