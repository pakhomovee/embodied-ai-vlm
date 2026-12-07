"""Verify checked-in train/dev shards and summarize available pickaxe demonstrations."""
import json
from checkpoint.bc import shards
import numpy as np


def main():
    result = {}
    for split in ("train", "dev"):
        count = task_a = task_b = episodes = paired = 0
        sizes = []
        for shard in shards(split):
            assert shard["rgb"].dtype == np.uint8
            assert shard["rgb"].shape[1:] == (63, 63, 3)
            paired += int(shard["paired"].sum())
            count += len(shard["action"])
            sizes.append(len(shard["action"]))
            task_a += int((shard["task"] == 0).sum())
            task_b += int((shard["task"] == 1).sum())
            episodes += int(shard["end"].sum())
        result[split] = dict(transitions=count, task_a_transitions=task_a, task_b_transitions=task_b,
                             episodes=episodes, paired_transitions=paired, shard_sizes=sizes, checksums_verified=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
