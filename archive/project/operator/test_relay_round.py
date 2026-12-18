import json
import hashlib
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import relay_round as r


class RelayTests(TestCase):
    def test_one_clock_only_and_idempotent_replay(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r, "channel", return_value={"url": "fixture"}):
            d = Path(tmp)
            (d / "orchestrator.json").write_text('{"state":"running","supervisor_pid":1}')
            (d / "round.json").write_text('{"start": 22}')
            entries = []
            for start in (11,22,33):
                for event in ("round_start", "new_best", "session_failed", "round_complete"):
                    entries.append(dict(event=event, title=event, body="sensitive error", time_cst="time",
                                        extra={"clock":{"start":start}}, deliveries=[{}] if event=="new_best" else []))
            (d / "progress_events.jsonl").write_text("".join(json.dumps(x)+"\n" for x in entries))
            calls = []
            def fake(ch, title, body):
                calls.append((title, body))
                return True, "HTTP 200"
            for _ in range(2):
                r.relay(d,22,hashlib.sha256(b"fixture").hexdigest(),fake,once=True)
            self.assertEqual(len(calls),3)
            self.assertNotIn("sensitive error",calls[1][1])
            self.assertIn("补发",calls[0][0])

    def test_partial_line_ignored(self):
        self.assertEqual(list(r.pending('{"event":',1,set())),[])
