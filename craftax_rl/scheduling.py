"""Admission based on running/reserved games, not unfinished group count."""


def can_start_group(reserved_games, capacity, group_size, ready_groups, max_ready):
    if min(reserved_games, ready_groups) < 0 or min(capacity, group_size, max_ready) < 1:
        raise ValueError("invalid rollout capacity")
    return ready_groups < max_ready and reserved_games + group_size <= capacity
