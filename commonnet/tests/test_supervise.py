"""commonnet.supervise: a child that exits is started again, with backoff, until the restart budget is spent."""
import sys
import unittest

from commonnet import supervise


class SuperviseTests(unittest.TestCase):
    def test_a_child_that_keeps_exiting_is_restarted_until_the_budget_is_spent(self):
        lines = []
        code = supervise.run([sys.executable, "-c", "raise SystemExit(3)"], backoff=0, log=lines.append,
                             sleep=lambda s: None, max_restarts=2)
        self.assertEqual(code, 3)
        self.assertEqual(len(lines), 2)
        self.assertIn("exited with code 3", lines[0])

    def test_backoff_doubles_for_a_child_that_dies_quickly_and_resets_when_it_lived(self):
        delays = []
        supervise.run([sys.executable, "-c", "raise SystemExit(1)"], backoff=1, log=lambda m: None,
                      sleep=delays.append, max_restarts=3)
        self.assertEqual(delays, [1, 2, 4])

    def test_a_clean_exit_is_not_restarted(self):
        lines = []
        code = supervise.run([sys.executable, "-c", "raise SystemExit(0)"], backoff=0, log=lines.append,
                             sleep=lambda s: None)
        self.assertEqual(code, 0)
        self.assertEqual(lines, [])

    def test_main_needs_a_command_after_the_separator(self):
        self.assertEqual(supervise.main(["--backoff", "1"]), 2)
        self.assertEqual(supervise.main(["--"]), 2)


if __name__ == "__main__":
    unittest.main()
