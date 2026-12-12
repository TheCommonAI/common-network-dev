"""Development services start without polling the public launch."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import join

class DevWaitlistService(unittest.TestCase):
    def test_worker_never_waits_even_with_legacy_enrolment(self):
        with tempfile.TemporaryDirectory() as root:
            home = Path(root)
            (home / "waitlist-installation-id").write_text("a" * 32)
            (home / "waitlist.json").write_text('{"registered":true}')
            run = mock.Mock(side_effect=AssertionError("must not poll"))
            sleep = mock.Mock(side_effect=AssertionError("must not wait"))
            join.wait_for_waitlist_launch(home=home, run=run, sleep=sleep)
            run.assert_not_called()
            sleep.assert_not_called()

if __name__ == "__main__":
    unittest.main()
