import unittest

import numpy as np

from prosl.evaluate import eligible_counts
from prosl.protocol import check_checkpoint, metadata, validate


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.symbols = np.array(list("ABCDEFGH"))
        self.split = dict(
            train_pos=[[0, 1]],
            train_neg=[[1, 2]],
            val_pos=[[3, 1]],
            val_neg=[[3, 0]],
            val_cold=[3],
            test_pos=[[4, 2]],
            test_neg=[[4, 1]],
            test_cold=[4],
        )
        self.split = {k: np.array(v) for k, v in self.split.items()}
        self.ck = dict(
            symbols=self.symbols, **metadata(self.split, self.symbols, 1, "CV2")
        )

    def test_matching_fold(self):
        check_checkpoint(self.ck, self.split, 1, "CV2")

    def test_reversed_duplicate(self):
        self.split["train_neg"] = self.split["train_pos"][:, ::-1]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            validate(self.split, self.symbols)

    def test_overlapping_queries(self):
        self.split["val_cold"] = np.array([3, 4])
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate(self.split, self.symbols)

    def test_wrong_endpoint(self):
        self.split["test_neg"] = np.array([[4, 5]])
        with self.assertRaisesRegex(ValueError, "visibility"):
            validate(self.split, self.symbols)

    def test_fold_identity(self):
        for fold, protocol in [(2, "CV2"), (1, "repeat")]:
            with self.assertRaises(ValueError):
                check_checkpoint(self.ck, self.split, fold, protocol)
        self.split["test_neg"] = np.array([[4, 0]])
        with self.assertRaisesRegex(ValueError, "split_digest"):
            check_checkpoint(self.ck, self.split, 1)
        self.ck["symbols"] = self.symbols[::-1]
        with self.assertRaisesRegex(ValueError, "gene_digest"):
            check_checkpoint(self.ck, self.split, 1)

    def test_ten_candidate_boundary(self):
        q = np.repeat([1, 2, 3], [10, 11, 12])
        y = np.zeros(len(q))
        y[[0, 10]] = 1
        self.assertEqual(eligible_counts(y, q), [2, 1])
