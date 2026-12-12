"""Development CLI never contacts or enrols in the public launch."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

class DevWaitlist(unittest.TestCase):
    def test_join_and_chat_ignore_closed_launch_and_offline_service(self):
        with tempfile.TemporaryDirectory() as root:
            home = Path(root)
            for enrolled in (False, True):
                if enrolled:
                    (home / "waitlist-installation-id").write_text("a" * 32)
                with mock.patch.object(common, "INSTALL_DIR", home), mock.patch.object(common, "http_json", side_effect=AssertionError("waitlist must not be contacted")) as transport:
                    self.assertTrue(common._waitlist_join_ready())
                    self.assertTrue(common._waitlist_join_ready(defer_launch=True))
                    self.assertTrue(common._waitlist_ready())
                    transport.assert_not_called()

    def test_explicit_waitlist_command_cannot_register_dev_install(self):
        output = io.StringIO()
        with mock.patch.object(common, "_register_waitlist") as register, contextlib.redirect_stdout(output):
            common.cmd_waitlist(["join", "--json"])
        register.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())["waitlist"], "disabled")

if __name__ == "__main__":
    unittest.main()
