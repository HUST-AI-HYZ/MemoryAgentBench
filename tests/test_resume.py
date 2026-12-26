import json
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import Mock, patch

from utils.eval_other_utils import metrics_summarization


class ResumeTest(unittest.TestCase):
    def test_resume_preserves_eventqa_answers_and_scores(self):
        # Loading saved results does not require a model or dataset client.
        with patch.dict(sys.modules, {"agent": Mock(), "conversation_creator": Mock()}):
            from initialization import load_existing_results

        config = {"sub_dataset": "eventqa_full", "debug": False}
        output = {
            "output": "Paris",
            "input_len": 2,
            "output_len": 1,
            "query_time_len": 1,
        }
        answers = ["Paris", "London"]
        metrics, results = metrics_summarization(
            output, "Which cities?", answers, config, defaultdict(list), [], 0, "cities"
        )
        self.assertEqual(metrics["eventqa_recall"], [0])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.json"
            path.write_text(json.dumps({"data": results}), encoding="utf-8")
            resumed_metrics, resumed_results, _, _ = load_existing_results(
                path, config, [[("Which cities?", answers, "cities")]]
            )

        self.assertEqual(resumed_metrics, metrics)
        self.assertEqual(resumed_results[0]["answer"], answers)
