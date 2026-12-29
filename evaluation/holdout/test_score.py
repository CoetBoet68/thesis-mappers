"""Verify scoring on known synthetic inputs and the released panel."""

import json
import unittest

import numpy as np
from sklearn.metrics import f1_score

from cases import make, HERE
from score import paired, holm, matrix, macro, weights, SEED, read
from binding import assess


class Methods(unittest.TestCase):
    def setUp(self):
        self.rows = make()
        self.mapping = [r for r in self.rows if r["plan"]]

    def test_panel_and_gold(self):
        self.assertEqual(self.rows, read(HERE / "holdout.jsonl"))
        self.assertEqual(len(self.rows), 1200)
        self.assertEqual(len(self.mapping), 900)
        self.assertEqual(len(set(r["family"] for r in self.mapping)), 225)
        self.assertEqual(sum(len(r["plan"]) - 1 for r in self.mapping), 1500)
        for row in self.mapping:
            scores = assess(row, row["label"], json.dumps(row["plan"]))
            self.assertEqual(scores["fields"], len(row["plan"]) - 1)
            for key in ("valid", "endpoint", "exact", "bound_json", "bound_endpoint"):
                self.assertEqual(scores[key], 1)

    def test_errors(self):
        row = next(r for r in self.mapping if r["task"] == "post")
        for raw in ['{"endpoint": 4}', "[]", "invalid", "[null]", '["a","b",null]']:
            self.assertEqual(assess(row, row["label"], raw)["exact"], 0)
        raw = json.dumps(row["plan"])
        wrong = assess(row, "github_context", raw)
        self.assertEqual((wrong["exact"], wrong["bound_json"]), (1, 0))
        changed = assess(
            row,
            row["label"],
            json.dumps(row["plan"][:-1] + ["not the original message"]),
        )
        self.assertEqual(
            (
                changed["endpoint"],
                changed["fields"],
                changed["exact"],
                changed["bound_json"],
            ),
            (1, 2, 0, 0),
        )
        extra = assess(row, row["label"], json.dumps(row["plan"] + ["extra"]))
        self.assertEqual((extra["fields"], extra["exact"]), (3, 0))

    def test_macro(self):
        rows = self.rows
        classes = sorted({r["label"] for r in rows})
        pred = {r["id"]: r for r in read(HERE / "predictions/intent.jsonl")}
        for name in ("deployed", "svm", "arctic", "lower", "keyword"):
            expected = f1_score(
                [r["label"] for r in rows],
                [pred[r["id"]][name] for r in rows],
                average="macro",
            )
            x = matrix(rows, pred, name, classes)
            self.assertAlmostEqual(expected, macro(x.sum(0)))

    def test_permutation(self):
        rng = np.random.default_rng(SEED)
        draws = weights(self.rows, "label", rng)
        self.assertTrue(np.all(draws.sum(1) == 300))
        v = rng.integers(0, 5, size=300)
        same = paired(v, v, draws, "exact", rng)
        self.assertEqual(
            (same["estimate"], same["lower"], same["upper"], same["p"]), (0, 0, 0, 1)
        )
        values = [dict(p=x) for x in [0.9, 0.04, 0.05, 0.002]]
        holm(values)
        self.assertTrue(
            np.allclose([v["holm_p"] for v in values], [0.9, 0.12, 0.12, 0.008])
        )


if __name__ == "__main__":
    unittest.main()
