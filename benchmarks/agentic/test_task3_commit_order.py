"""Regression: block outer feature/label parsing until both choices are committed."""
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest

import numpy as np
import openml_task3_pilot as pilot


class CommitOrderTest(unittest.TestCase):
    def test_both_models_committed_before_outer_partition_is_parsed(self):
        train = set(range(40))
        holdout = set(range(40, 50))
        events = []
        real_dump = pilot.joblib.dump
        real_sha = pilot.sha

        def checked_read(path, indices):
            if indices == holdout:
                self.assertEqual(events, ["train", "dump:logistic", "sha:logistic",
                                          "dump:extra_trees", "sha:extra_trees"])
                events.append("holdout")
            else:
                self.assertEqual(indices, train)
                events.append("train")
            y = np.array([str(i % 2) for i in sorted(indices)])
            return y[:, None], y

        def checked_dump(model, path):
            events.append("dump:" + path.stem)
            return real_dump(model, path)

        def checked_sha(path):
            if path == data:
                return pilot.DATA_SHA
            if path == splits:
                return pilot.SPLIT_SHA
            events.append("sha:" + path.stem)
            return real_sha(path)

        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "dataset"
            splits = Path(temp) / "splits"
            with (patch.object(pilot, "read_partition", side_effect=checked_read),
                  patch.object(pilot, "load_fold", return_value=(train, holdout)),
                  patch.object(pilot, "sha", side_effect=checked_sha),
                  patch.object(pilot.joblib, "dump", side_effect=checked_dump)):
                report = pilot.run(data, splits)
        self.assertEqual(events[-1], "holdout")
        self.assertEqual(report["test_rows"], 10)
        self.assertTrue(all(r["test_balanced_accuracy"] == 1.0 for r in report["results"].values()))


if __name__ == "__main__":
    unittest.main()
