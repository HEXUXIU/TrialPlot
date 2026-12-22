from pathlib import Path
import tempfile
import unittest

from pendigits_writer_dev import digest, folds, read_training


class WriterFoldsTest(unittest.TestCase):
    def test_writer_groups_stay_whole_and_rows_are_covered_once(self):
        writers = [i % 10 for i in range(153)]
        groups = folds(writers)
        self.assertEqual(len(groups), 5)
        self.assertEqual(sorted(i for group in groups for i in group), list(range(153)))
        self.assertEqual([len({writers[i] for i in group}) for group in groups], [2] * 5)
        self.assertEqual(len({digest(group) for group in groups}), 5)
        self.assertEqual(groups, folds(writers))

    def test_groups_too_few_or_indivisible_are_refused(self):
        for n in (1, 4, 6):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "writer groups"):
                folds(list(range(n)))

    def test_wrong_archive_stops_before_zip_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "different.zip"
            path.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "pinned source"):
                read_training(path)
