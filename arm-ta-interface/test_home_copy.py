"""Hardware-free test of the actual console adapter and normalized command path."""
import subprocess
import sys
import time
import unittest
from types import SimpleNamespace

import numpy as np

import run


class HomeCopyAdapterTest(unittest.TestCase):
    def test_readiness_and_step(self):
        # The TA snapshot and Home Copy use separate packages named so101.
        # Match the launcher by loading this console in a fresh interpreter.
        if __name__ != "__main__":
            subprocess.run([sys.executable, __file__], check=True)
            return
        run.configure(True)
        from home_copy_eval import START, PROMPT

        ctl = run.HomeController(SimpleNamespace(policy=run.COPY_POLICY, port='mock', id='mock',
                                                degrees=False, phone='Phone', wrist='Wrist', home_copy=True))
        ctl.policy.reset(task_name="home copy", normalized=True)
        scale = run.console.normalized_scale([2697, 2382, 2197, 2334, 4095])
        ctl.scales = {"right_arm": scale}
        ctl.policy.set_normalized_scales(ctl.scales)
        policy = ctl.policy.policy.controller
        phone = np.full((720, 1280, 3), 180, np.uint8)
        for x, y in policy.phone.marks.round().astype(int):
            phone[y-15:y+15, x-15:x+15] = 0
        ctl.frames = {"Phone": (time.monotonic(), phone), "Wrist": (time.monotonic(), phone[:480, :640].copy())}
        state = np.array(START)
        for _ in range(2):
            result = ctl.action({'task': {'prompt': PROMPT, 'name': 'home copy'},
                                 'images': ctl.images('home copy'), 'state': {'right_arm': state / scale}}, 1)
            self.assertEqual(result.shape, (1, 6))
            command = result[0] * scale
            self.assertLessEqual(np.max(abs(command[:5] - state[:5])), 1.501)
            state = command
        self.assertIsNotNone(policy.phone.last_marks)


if __name__ == "__main__":
    unittest.main()
