"""Reproduce the published replay score and compare a fresh spatial extraction pass."""
import argparse
from collections import Counter
import json
from pathlib import Path

from score import HERE, build, read


def compare(source, spatial_labels):
    published = read(HERE / 'scores.jsonl')
    if published != build(source):
        raise ValueError('published scores no longer reproduce from published inputs')
    refreshed = build(source, spatial_labels)
    if len(refreshed) != len(published):
        raise ValueError('incomplete coverage')
    changes = Counter()
    samples = []
    for a,b in zip(published,refreshed,strict=True):
        if (a['ep'],a['turn']) != (b['ep'],b['turn']):
            raise ValueError('unaligned replay keys')
        changes['turns'] += 1
        for sign in ('bonus','penalty'):
            if a[sign] != b[sign]:
                changes[f'{sign}_gained' if b[sign] else f'{sign}_lost'] += 1
        if a['thinking'] != b['thinking']:
            changes['net_changed'] += 1
            samples.append((a['ep'],a['turn'],a['thinking'],b['thinking']))
        changes['new_bonus_turns'] += bool(b['bonus'])
        changes['new_penalty_turns'] += bool(b['penalty'])
    return changes, samples


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--labels',type=Path,default=HERE/'coverage-replay-claims.jsonl')
    args = p.parse_args()
    changes,samples = compare(args.source,args.labels)
    print(json.dumps(changes,indent=2))
    for sample in samples:
        print(*sample)
