"""Tests for publishing and reproducing the wall controller evaluations."""

import json
import unittest
from unittest.mock import patch

from audit_contact import confirmed_correction
from evaluate import examples
from revision import select_revision


class EvaluationTests(unittest.TestCase):
    def test_loaded_proof_has_same_semantics_before_and_after_saving(self):
        row = {
            "case": {"event": "inward_loaded"},
            "handoff": 729,
            "proof": {"neighbor": 0, "riders": [4]},
            "slides": [{"start": 1134, "body": 0, "riders": (4,)}],
        }
        with patch("audit_contact.check_slide", return_value={"confirmed": True}) as check:
            self.assertTrue(confirmed_correction(None, row))
            self.assertTrue(confirmed_correction(None, json.loads(json.dumps(row))))
            self.assertEqual(check.call_count, 2)
            for wrong in ((), (1,), (0, 4), (4, 1), None):
                row["slides"][0]["riders"] = wrong
                self.assertFalse(confirmed_correction(None, row))
            self.assertEqual(check.call_count, 2)
            row["slides"][0].update(riders=(4,), start=728)
            self.assertFalse(confirmed_correction(None, row))
            row["slides"][0].update(start=730, body=1)
            self.assertFalse(confirmed_correction(None, row))
            row["slides"][0]["body"] = 0
            check.return_value = {"confirmed": False}
            self.assertFalse(confirmed_correction(None, row))

    def test_published_cases_do_not_claim_held_out_status(self):
        self.assertEqual(examples("wall44")[0].shape, (4, 4))
        self.assertEqual(examples("repair")[0], examples("nudge-strong")[5])
        self.assertEqual(examples("repair")[0].slot, 2)
        for name in ("distribution", "reset-strong", "reset-moderate", "nudge-strong"):
            cases = examples(name)
            self.assertEqual(len(cases), 100)
            self.assertEqual(len({c.seed for c in cases}), 100)
            self.assertFalse(any(c.suite == "qualification" for c in cases))
        with self.assertRaises(ValueError):
            examples("unknown")

    def test_frozen_revision_cannot_be_silently_changed(self):
        self.assertEqual(select_revision(None, None), "216")
        self.assertEqual(select_revision("218", None), "218")
        self.assertEqual(select_revision(None, "218"), "218")
        self.assertEqual(select_revision("221", "221"), "221")
        with self.assertRaises(ValueError):
            select_revision("216", "218")
        with self.assertRaises(ValueError):
            select_revision("invalid", None)
