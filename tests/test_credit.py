import unittest
from craftax_rl.credit import discounted_returns, turn_advantages, sampled_advantages, InvalidReplyLoop


class CreditTests(unittest.TestCase):
    def test_reward_to_go_excludes_past_rewards(self):
        self.assertEqual(discounted_returns([1, 0, -1]), [0, -1, -1])
        self.assertEqual(discounted_returns([1, 2, 4], .5), [3, 4, 4])

    def test_equal_episode_returns_can_have_turn_signal(self):
        self.assertEqual(turn_advantages([[1, 0], [0, 1]]), [[0, -1], [0, 1]])

    def test_leave_one_out_and_terminated_peer(self):
        self.assertEqual(turn_advantages([[1, 2], [3], [0, 4]]),
                         [[-.5, 0], [-.5], [1, 3]])

    def test_discounted_start_state_objective(self):
        self.assertEqual(turn_advantages([[0, 2], [0, 0]], .5), [[1, 1], [-1, -1]])

    def test_alignment_uses_target_token_boundary(self):
        self.assertEqual(sampled_advantages([3, 8, 14], [6, 7, 8, 12], [2, -3]), [2, 2, -3, -3])
        for indices, adv in [([2], [2, 3]), ([14], [2, 3]), ([7], [2])]:
            with self.assertRaises(ValueError):
                sampled_advantages([3, 8, 14], indices, adv)

    def test_bad_inputs(self):
        for rewards, gamma in [([float('nan')], 1), ([1], -1), ([1], 2)]:
            with self.assertRaises(ValueError):
                discounted_returns(rewards, gamma)
        with self.assertRaises(ValueError):
            turn_advantages([[1]])

    def test_valid_actions_never_trigger_loop_guard(self):
        guard = InvalidReplyLoop(3)
        self.assertFalse(any(guard.update('{"action":"DO"}', True) for _ in range(100)))

    def test_loop_requires_consecutive_same_invalid_reply(self):
        guard = InvalidReplyLoop(3)
        self.assertFalse(guard.update('bad', False))
        self.assertFalse(guard.update('bad', False))
        self.assertFalse(guard.update('good', True))
        self.assertFalse(guard.update('bad', False))
        self.assertFalse(guard.update(' bad ', False))
        self.assertTrue(guard.update('bad', False))
        self.assertFalse(guard.update('different', False))
        disabled = InvalidReplyLoop()
        self.assertFalse(any(disabled.update('', False) for _ in range(100)))


if __name__ == '__main__':
    unittest.main()
