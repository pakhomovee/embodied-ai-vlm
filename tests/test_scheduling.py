import unittest
from craftax_rl.scheduling import can_start_group


class RolloutCapacityTests(unittest.TestCase):
    def test_stragglers_do_not_reserve_finished_games(self):
        # Six groups of eight each have one game left. The old group-based
        # calculation reserves all 48 slots; there are actually 42 free slots.
        self.assertTrue(can_start_group(6, 48, 8, 7, 8))

    def test_entire_new_group_must_fit(self):
        self.assertTrue(can_start_group(40, 48, 8, 0, 8))
        self.assertFalse(can_start_group(41, 48, 8, 0, 8))
        self.assertFalse(can_start_group(48, 48, 8, 0, 8))

    def test_ready_queue_backpressure_still_applies(self):
        self.assertFalse(can_start_group(0, 48, 8, 8, 8))
        self.assertFalse(can_start_group(0, 48, 8, 9, 8))

    def test_release_and_reserve_never_exceed_capacity(self):
        games = 48
        for _ in range(80):
            games -= 1
            if can_start_group(games, 48, 8, 0, 8):
                games += 8
            self.assertLessEqual(games, 48)
            self.assertGreaterEqual(games, 0)
