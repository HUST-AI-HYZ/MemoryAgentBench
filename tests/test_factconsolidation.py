"""Integration checks for the published Conflict_Resolution split at 7ea06698."""

import os
import unittest
from collections import Counter
from pathlib import Path

from utils.audit_factconsolidation import audit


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
