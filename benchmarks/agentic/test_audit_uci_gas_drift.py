import unittest
from unittest.mock import patch

from audit_uci_gas_drift import decimal_key,parse_batch,audit_batches


def line(label,first="1",third="3"):
    values=[str(i) for i in range(1,129)]
    values[0]=first;values[2]=third
    return (str(label)+" "+" ".join(f"{i}:{v}" for i,v in enumerate(values,1))+"\n").encode()


class GasDriftAuditTest(unittest.TestCase):
    def test_decimal_canonical_and_float_rounding(self):
        self.assertEqual(decimal_key("1.000"),decimal_key("10e-1"))
        self.assertEqual(decimal_key("-0.0"),decimal_key("0"))
        a=parse_batch(line(1,"1.0000000000000001"))[0][1]
        b=parse_batch(line(1,"1.0000000000000002"))[0][1]
        self.assertNotEqual(a["full_decimal"],b["full_decimal"])
        # 1.00000000000000001 and 1.0 round to binary64 equal.
        c=parse_batch(line(1,"1.00000000000000001"))[0][1]
        d=parse_batch(line(1,"1"))[0][1]
        self.assertNotEqual(c["full_decimal"],d["full_decimal"])
        self.assertEqual(c["full_binary64"],d["full_binary64"])
        e=parse_batch(line(1,third="999"))[0][1]
        self.assertNotEqual(d["full_decimal"],e["full_decimal"])
        self.assertEqual(d["steady_only_decimal"],e["steady_only_decimal"])

    def test_malformed_rows_refuse(self):
        for raw in (line(0),line(1).replace(b"1:1 ",b"2:1 ",1),line(1,"nan"),line(1,"1e999"),b""):
            with self.assertRaises(ValueError):parse_batch(raw)

    def test_chronological_windows_and_projection_collision_counts(self):
        batches={i:parse_batch(line(1,first=str(i))) for i in range(1,11)}
        # Exact test vector matches an earlier fit value; projection also
        # collapses a distinct transient response in another later batch.
        batches[10]=parse_batch(line(2,first="2"))
        batches[9]=parse_batch(line(1,first="3",third="999"))
        with patch("audit_uci_gas_drift.NROWS",10):
            r=audit_batches(batches)
        f8,f9,f10=r["chronological_candidate_windows"]
        self.assertEqual(f8["roles"],{"fit":[1,2,3,4,5,6],"validation":[7],"test":[8]})
        self.assertEqual(f9["exact_key_overlap"]["full_decimal"]["fit_test"],0)
        self.assertEqual(f9["exact_key_overlap"]["steady_only_decimal"]["fit_test"],1)
        self.assertEqual(f10["exact_key_overlap"]["full_decimal"]["fit_test"],1)
        self.assertEqual(r["representations"]["full_decimal"]["conflicting_label_groups"],1)
        self.assertFalse(f10["all_classes_in_each_role"])
        self.assertFalse(r["iid_suite_admitted"])
