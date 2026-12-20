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
        self.assertEqual(self.check(*self.bind()), {"pairs_checked": 36, "row_memberships_disjoint": True})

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
