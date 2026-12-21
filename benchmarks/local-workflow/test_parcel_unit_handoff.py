from decimal import Decimal
import unittest

from parcel_unit_handoff import scaled


class ParcelUnitHandoffTest(unittest.TestCase):
    def test_explicit_unit_conversion_does_not_round_decimal_values(self):
        original = [["40", "4.125"], ["0.1", "20"]]
        changed = scaled(original, Decimal(10))
        self.assertEqual(changed, [["400", "41.250"], ["1.0", "200"]])
        restored = scaled(changed, Decimal("0.1"))
        self.assertEqual([[Decimal(x) for x in row] for row in restored],
                         [[Decimal(x) for x in row] for row in original])
        self.assertEqual(original[0], ["40", "4.125"])
