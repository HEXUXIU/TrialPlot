import unittest
from unittest.mock import patch

import connect4_train_probe as probe


class TrainProbeTest(unittest.TestCase):
    def test_encoding_injective_and_no_false_order(self):
        board = list("012" * 14)
        encoded = probe.encode_board(board)
        self.assertEqual(len(encoded), len(set(probe.COLUMNS)))
        self.assertEqual(encoded[:6], ["0", "0", "1", "0", "0", "1"])
        self.assertEqual(
            [probe.DECODE[tuple(encoded[i:i + 2])] for i in range(0, 84, 2)], board,
        )
        for board in (["0"] * 41, ["0"] * 41 + ["?"]):
            with self.assertRaises(ValueError):
                probe.encode_board(board)

    def test_training_selection_is_order_independent_and_rejects_overlap(self):
        split = [["TRAIN", str(i), "0", "0"] for i in range(3)]
        split.append(["TEST", "3", "0", "0"])
        split.append(["TRAIN", "3", "0", "1"])
        with patch.object(probe, "ROW_COUNT", 4), patch.object(probe, "SAMPLE_SIZE", 2):
            chosen = probe.sample_ids(split)
            self.assertEqual(chosen, probe.sample_ids(reversed(split)))
            self.assertEqual(len(chosen), 2)
            self.assertTrue(set(chosen) <= {0, 1, 2})
            with self.assertRaisesRegex(ValueError, "overlaps"):
                probe.sample_ids(split + [["TRAIN", "3", "0", "0"]])

    def test_held_rows_are_not_decoded_or_parsed(self):
        portable = b",".join([b"1"] * 42 + [b"2"])
        raw = b"@DATA\n\xff\x00malformed\n" + portable + b"\n"
        self.assertEqual(list(probe.records(raw, {1})), [(["1"] * 42, "2")])
