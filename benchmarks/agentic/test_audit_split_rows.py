import hashlib
import json
import unittest

from audit_split_rows import KEY, PARTS, PROTOCOL, audit, row_digest
from test_validate_manifest import fixture
from validate_manifest import TEMPLATE, validate


class SplitAuditTest(unittest.TestCase):
    def setUp(self):
        self.manifest = fixture()
        self.template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
        self.pairs = []
        for cell in self.manifest["cells"][::3]:
            base = 100 * cell["outer_fold"]
            self.pairs.append({**{k: cell[k] for k in KEY}, "train": [base, base + 1],
                               "validation": [base + 2], "test": [base + 3]})
        self.registry = self.encode({"protocol": "trialplot-frozen-pair-registry-v1",
                                     "pairs": [{k: p[k] for k in KEY} for p in self.pairs]})
        self.manifest["dataset_registry_digest"] = self.pin(self.registry)

    @staticmethod
    def encode(value):
        return json.dumps(value).encode()

    @staticmethod
    def pin(raw):
        return hashlib.sha256(raw).hexdigest()

    def raw_ledger(self):
        return self.encode({"protocol": PROTOCOL, "pairs": self.pairs})

    def bind(self):
        by_key = {tuple(p[k] for k in KEY): p for p in self.pairs}
        for cell in self.manifest["cells"]:
            for part, field in PARTS.items():
                cell[field] = row_digest(by_key[tuple(cell[k] for k in KEY)][part])
        raw = self.raw_ledger()
        self.manifest["sealed_test_registry_digest"] = self.pin(raw)
        return raw, self.pin(raw)

    def check(self, raw, pin):
        return audit(self.manifest, self.template, self.registry, raw, pin)

    def test_audits_all_pairs(self):
        self.pairs[1]["train"].append(self.pairs[0]["test"][0])
        self.assertEqual(self.check(*self.bind()), {
            "pairs_checked": 36, "row_memberships_disjoint": True,
            "outer_test_folds_checked": 36, "outer_test_rows_disjoint": True,
        })

    def test_distinct_outer_test_folds_cannot_repeat_a_record(self):
        # Test digests differ, and each fold has no internal overlap.
        self.pairs[0]["test"] = [3, 50000]
        self.pairs[1]["test"] = [103, 50000]
        raw, pin = self.bind()
        self.assertEqual(validate(self.manifest, self.template, self.registry), [])
        with self.assertRaisesRegex(ValueError, r"ledger\.pairs\[1\]: test records overlap distinct outer folds") as err:
            self.check(raw, pin)
        self.assertNotIn("50000", str(err.exception))

    def test_same_test_fold_can_repeat_with_another_seed(self):
        self.pairs.append(dict(self.pairs[0], seed=99, train=[901, 902]))
        self.manifest["cells"].extend(dict(cell, seed=99) for cell in self.manifest["cells"][:3])
        self.registry = self.encode({"protocol": "trialplot-frozen-pair-registry-v1",
                                     "pairs": [{k: p[k] for k in KEY} for p in self.pairs]})
        self.manifest["dataset_registry_digest"] = self.pin(self.registry)
        audited = self.check(*self.bind())
        self.assertEqual(audited["pairs_checked"], 37)
        self.assertEqual(audited["outer_test_folds_checked"], 36)

    def test_different_matching_digests_can_still_hide_shared_records(self):
        for part in ("train", "validation"):
            with self.subTest(part=part):
                self.pairs[0][part].append(self.pairs[0]["test"][0])
                raw, pin = self.bind()
                self.assertEqual(validate(self.manifest, self.template, self.registry), [])
                with self.assertRaisesRegex(ValueError, f"{part} and test overlap"):
                    self.check(raw, pin)
                self.pairs[0][part].pop()

    def test_malformed_and_duplicate_ids(self):
        for replacement, expected in (([True], "nonnegative integer"), ([], "nonempty"), ([7, 7], "duplicate IDs")):
            with self.subTest(replacement=replacement):
                self.pairs[0]["train"] = replacement
                with self.assertRaisesRegex(ValueError, expected):
                    self.check(*self.bind())

    def test_independent_pin_and_each_row_commitment_are_checked(self):
        raw, pin = self.bind()
        with self.assertRaisesRegex(ValueError, "independent pin"):
            self.check(raw, "0" * 64)
        self.pairs[0]["train"].reverse()
        raw = self.raw_ledger()
        self.manifest["sealed_test_registry_digest"] = self.pin(raw)
        with self.assertRaisesRegex(ValueError, "row digest mismatch"):
            self.check(raw, self.pin(raw))

    def test_missing_pair_fails_even_if_re_pinned(self):
        self.bind()
        self.pairs.pop()
        raw = self.raw_ledger()
        self.manifest["sealed_test_registry_digest"] = self.pin(raw)
        with self.assertRaisesRegex(ValueError, "missing registered pairs"):
            self.check(raw, self.pin(raw))
