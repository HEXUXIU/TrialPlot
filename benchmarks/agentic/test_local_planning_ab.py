"""Stage guards for the development-only planning harness."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import local_planning_ab as ab
import openml_task3_pilot as pilot


class PlanningStageTest(unittest.TestCase):
    def trial(self, choices, *, corrupt=False):
        args = SimpleNamespace(**{n: Path(n).resolve() for n in
                                 ("data", "split", "model", "archive", "cli")})
        train, test = set(range(40)), set(range(40, 50))
        events = []
        pins = dict(data=ab.DATA_SHA, split=ab.SPLIT_SHA, model=ab.MODEL,
                    archive=ab.ARCHIVE, cli=ab.CLI)
        real_dump = pilot.joblib.dump
        real_load = pilot.joblib.load
        artifacts = []

        def read(_path, indices):
            events.append("test" if indices == test else "train")
            y = np.array([str(i % 2) for i in sorted(indices)])
            return y[:, None], y

        def choose(*_):
            offset = events.count("choose")
            events.append("choose")
            if corrupt and offset == 3:
                artifacts[-1].write_bytes(b"altered")
            return dict(choice=choices[offset])

        def dump(pipeline, path):
            artifacts.append(path)
            return real_dump(pipeline, path)

        def load(blob):
            events.append("load")
            return real_load(blob)

        with (patch.object(ab, "sha", side_effect=lambda p: pins.get(p.name) or pilot.sha(p)),
              patch.object(ab, "load_fold", return_value=(train, test)),
              patch.object(ab, "read_partition", side_effect=read),
              patch.object(ab, "invoke", side_effect=choose),
              patch.object(pilot.joblib, "dump", side_effect=dump),
              patch.object(pilot.joblib, "load", side_effect=load)):
            if corrupt:
                with self.assertRaisesRegex(RuntimeError, "committed artifact changed"):
                    ab.run(args)
                return events
            return events, ab.run(args)

    def test_ab_and_replay_finish_before_first_test_read(self):
        events, report = self.trial(["extra_trees", "logistic", "logistic", "extra_trees"])
        self.assertEqual(events, ["train"] + ["choose"] * 4 + ["load", "load", "test"])
        self.assertEqual(report["primary_difference"], 0.0)

    def test_changed_artifact_blocks_test_and_all_model_loads(self):
        events = self.trial(["logistic", "extra_trees", "extra_trees", "logistic"], corrupt=True)
        self.assertEqual(events, ["train"] + ["choose"] * 4)

    def test_replay_cannot_trigger_test_when_both_primary_choices_invalid(self):
        events, report = self.trial([None, None, "logistic", "extra_trees"])
        self.assertEqual(events, ["train"] + ["choose"] * 4)
        self.assertEqual(report["primary"]["bare"]["test_balanced_accuracy"], 0.0)
        self.assertEqual(report["primary"]["scaffold"]["test_balanced_accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
