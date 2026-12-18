"""Single-room state isolation tests, using temporary clock records only."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import round as clock


class IndependentClocks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.audit = root / "audit"
        self.enterContext(patch.multiple(clock, BASE=root, AUDIT=self.audit, STATE=self.audit/"round.json",
                                         ROOMS=clock.ALL_ROOMS))
        self.enterContext(patch.dict(os.environ, PAN_ROOM_SCOPE=""))
        for name in clock.ALL_ROOMS:
            (root / "rooms" / name / "etc").mkdir(parents=True)
            path = self.audit / "single" / name
            path.mkdir(parents=True)
            (path / "round.json").write_text(json.dumps(dict(status="stopped", agent=name)))

    def test_mcp_discovers_only_its_own_clock(self):
        clock.select_scope("status", ["--room", "gemini"])
        self.assertEqual(set(clock.ROOMS), {"gemini"})
        self.assertEqual(clock.read()["agent"], "gemini")
        clock.archive_clock("test")
        self.assertTrue((self.audit/"single/astra/round.json").is_file())

    def test_exec_cannot_cross_scope(self):
        os.environ["PAN_ROOM_SCOPE"] = "astra"
        with self.assertRaises(SystemExit):
            clock.select_scope("exec", ["gemini", "pwd"])

    def test_independent_clock_never_overwrites_other_public_clock(self):
        clock.select_scope("exec", ["astra", "pwd"])
        state = dict(stage="stage2_gf2", status="running", start=3, end=10, budget_hours=24)
        clock.persist(state)
        self.assertEqual(json.loads((clock.BASE/"rooms/astra/etc/round.json").read_text())["stage"], "stage2_gf2")
        self.assertFalse((clock.BASE/"rooms/gemini/etc/round.json").exists())
        self.assertFalse((self.audit/"round.json").exists())

    def test_paired_fallback_when_no_single_record(self):
        (self.audit/"single/astra/round.json").unlink()
        clock.select_scope("status", ["--room", "astra"])
        self.assertEqual(clock.ROOMS, clock.ALL_ROOMS)
        self.assertEqual(clock.STATE, self.audit/"round.json")
