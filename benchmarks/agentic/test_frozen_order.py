import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_validate_manifest import fixture
from validate_manifest import TEMPLATE, registry_spec, validate

FIELDS = ("dataset_id", "dataset_version", "outer_fold", "seed")


class FrozenOrderTest(unittest.TestCase):
    def prepare(self):
        trial = fixture()
        trial["order_seed"] = 92
        pairs = [{**{k: cell[k] for k in FIELDS}, "stratum": "A" if cell["dataset_id"] < 7 else "B"}
                 for cell in trial["cells"][::3]]
        return trial, {"protocol": "trialplot-frozen-pair-registry-v2", "order_seed": 92, "pairs": pairs}

    def registry(self, obj):
        raw = json.dumps(obj).encode()
        pin = hashlib.sha256(raw).hexdigest()
        errors = []
        _, planned = registry_spec(raw, pin, errors, order_seed=obj["order_seed"])
        self.assertEqual(errors, [])
        return raw, pin, planned

    def test_order_is_seeded_stratified_and_independent_of_registry_list_order(self):
        _, registry = self.prepare()
        raw, pin, plan = self.registry(registry)
        counts = {name: [v[1] for v in plan.values() if v[0] == name] for name in ("A", "B")}
        for order in counts.values():
            self.assertTrue(all(a != b for a, b in zip(order, order[1:])))
            self.assertLessEqual(abs(order.count("T-B") - order.count("B-T")), 1)
        registry["pairs"].reverse()
        self.assertEqual(list(self.registry(registry)[2].items()), list(plan.items()))
        registry["order_seed"] += 1
        self.assertNotEqual(self.registry(registry)[2], plan)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            path.write_bytes(raw)
            result = subprocess.run([sys.executable, str(TEMPLATE.with_name("show_frozen_order.py")), str(path)],
                                    capture_output=True, text=True, check=True)
            output = json.loads(result.stdout)
            self.assertEqual(output["dataset_registry_digest"], pin)
            self.assertEqual([(tuple(row[k] for k in FIELDS), (row["stratum"], row["pair_order"]))
                              for row in output["pairs"]], list(plan.items()))

    def test_balanced_but_swapped_pair_orders_fail_strict_validation(self):
        trial, registry = self.prepare()
        raw, pin, plan = self.registry(registry)
        template = json.loads(TEMPLATE.read_text())
        trial["dataset_registry_digest"] = pin
        for cell in trial["cells"]:
            cell["stratum"], cell["pair_order"] = plan[tuple(cell[k] for k in FIELDS)]
        self.assertEqual(validate(trial, template, raw), [])
        first = next(k for k, value in plan.items() if value == ("A", "T-B"))
        second = next(k for k, value in plan.items() if value == ("A", "B-T"))
        for cell in trial["cells"]:
            key = tuple(cell[k] for k in FIELDS)
            if key in (first, second):
                cell["pair_order"] = "T-B" if key == second else "B-T"
        self.assertEqual(validate(trial, template), [])  # totals still balance
        self.assertEqual(sum("differs from frozen schedule" in e for e in validate(trial, template, raw)), 6)
        trial["order_seed"] += 1
        self.assertTrue(any("must match the frozen" in e for e in validate(trial, template, raw)))

    def test_same_dataset_cannot_switch_stratum_between_folds(self):
        trial, registry = self.prepare()
        registry["pairs"][1]["stratum"] = "B"
        raw = json.dumps(registry).encode()
        trial["dataset_registry_digest"] = hashlib.sha256(raw).hexdigest()
        errors = validate(trial, json.loads(TEMPLATE.read_text()), raw)
        self.assertTrue(any("dataset changes strata" in e for e in errors))
