"""Fact consolidation checks using examples from Conflict_Resolution at 7ea06698."""

import os
import unittest
from collections import Counter
from pathlib import Path

from utils.audit_factconsolidation import audit, consolidate, resolve


class TestConsolidation(unittest.TestCase):
    def test_requires_heading(self):
        for context in ("", "137. rugby was created in the country of England."):
            with self.subTest(context=context), self.assertRaisesRegex(ValueError, "heading"):
                consolidate(context, {})

    def test_overwrite_and_missing_hop(self):
        # From mh_32k_no33, with the older fact last to check that IDs decide the winner.
        context = (
            "Here is a list of facts:\n"
            "844. shooting guard is associated with the sport of rugby.\n"
            "413. rugby was created in the country of Indonesia.\n"
            "137. rugby was created in the country of England."
        )
        facts = {
            "shooting guard is associated with the sport of rugby.": {
                ("shooting guard", "P641", "rugby")
            },
            "rugby was created in the country of Indonesia.": {("rugby", "P495", "Indonesia")},
            "rugby was created in the country of England.": {("rugby", "P495", "England")},
        }
        latest = consolidate(context, facts)
        self.assertEqual(
            resolve(latest, "shooting guard", ["P641", "P495"]),
            ("Indonesia", [844, 413], None),
        )
        self.assertEqual(
            resolve(latest, "shooting guard", ["P641", "P495", "P36"]),
            (None, [844, 413], {"subject": "Indonesia", "relation": "P36"}),
        )


@unittest.skipUnless(
    os.getenv("CONFLICT_PARQUET") and os.getenv("MQUAKE_DIR"),
    "Set CONFLICT_PARQUET and MQUAKE_DIR to run against the original data",
)
class TestFactConsolidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        records = audit(Path(os.environ["CONFLICT_PARQUET"]), Path(os.environ["MQUAKE_DIR"]))
        cls.rows = {row["qa_pair_id"]: row for row in records}

    def test_published_split(self):
        counts = Counter(row["status"] for row in self.rows.values())
        self.assertEqual(counts, {"match": 730, "different": 52, "missing_edge": 18})

    def test_overwrites(self):
        for key, ids, answer in (
            ("mh_32k_no3", [2035, 1628, 1777], "Alassane Dramane Ouattara"),
            ("mh_64k_no5", [1668, 2943, 3498], "Washington, D.C."),
            ("mh_262k_no2", [10793, 16800, 9097, 7238], "Antarctica"),
            ("sh_32k_no8", [1929], "Washington, D.C."),
        ):
            with self.subTest(key=key):
                row = self.rows["factconsolidation_" + key]
                self.assertEqual(row["fact_ids"], ids)
                self.assertEqual(row["latest"], answer)
                self.assertEqual(row["status"], "different")

    def test_missing_capital_after_overwrite(self):
        row = self.rows["factconsolidation_mh_32k_no33"]
        self.assertEqual(row["fact_ids"], [1311, 844, 413])
        self.assertEqual(row["missing_edge"], {"subject": "Indonesia", "relation": "P36"})
        self.assertIsNone(row["latest"])
        self.assertEqual(row["status"], "missing_edge")
