"""Small regression tests using synthetic listeners, labels, and playlists."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from kkbox.evaluation.metrics import gauc, paired_change
from kkbox.evaluation.submission import verify
from kkbox.features.feedback import retrieval
from kkbox.features.playlist import links
from kkbox.features.session import temporal
from kkbox.models.correction import estimate_weights


class Tests(unittest.TestCase):
    def test_ties_and_excluded_listener(self):
        u = np.array([1, 1, 2, 2, 3, 3, 3])
        y = np.array([1, 0, 1, 0, 0, 0, 0])
        p = np.array([0.5, 0.5, 0.3, 0.1, 0.1, 0.5, 0.2])
        q = np.array([0.6, 0.5, 0.3, 0.1, 0.2, 0.6, 0.2])
        self.assertAlmostEqual(gauc(y, p, u), 0.75)
        self.assertAlmostEqual(
            paired_change(p, q, y, u)["paired_auc_gain"], roc_auc_score(y, q) - roc_auc_score(y, p)
        )

    def test_self_exclusion_and_label_boundary(self):
        with TemporaryDirectory() as d:
            cache = Path(d)

            def put(key, values):
                np.save(cache / (key + ".npy"), np.array(values, dtype=np.int32))

            put("train_user", [1, 1, 1, 1, 2, 2])
            put("train_song", [1, 2, 1, 2, 1, 2])
            put("train_source", [2, 2, 2, 2, 2, 2])
            put("train_target", [1, 0, 1, 1, 0, 0])
            put("artist_name", [0, 1, 2])
            put("reg", [-500, -50, -51])
            put("expiry", [-500, 7, 20])
            put("song_length", [0, 200, 260])
            p = np.full(4, 0.5)
            with (
                patch("kkbox.data.loader.EDGES", np.array([0, 0, 0, 2, 6, 6])),
                patch("kkbox.features.session.EDGES", np.array([0, 0, 0, 2, 6, 6])),
                patch("kkbox.features.feedback.EDGES", np.array([0, 0, 0, 2, 6, 6])),
                patch("kkbox.features.playlist.EDGES", np.array([0, 0, 0, 2, 6, 6])),
            ):
                evidence = links(cache, 3, p)
                # Only listener 1 contributed to the historical sequence.
                self.assertEqual(evidence["peer_within"][0], 0.0)
                self.assertGreater(evidence["peer_within"][2], 0.0)
                for func in (retrieval, temporal):
                    x = func(cache, 3, p)
                    put("train_target", [1, 0, 0, 0, 1, 1])
                    other = func(cache, 3, p)
                    for key in x:
                        self.assertTrue(np.isfinite(x[key]).all())
                        np.testing.assert_array_equal(x[key], other[key])
                    put("train_target", [1, 0, 1, 1, 0, 0])

    def test_weight_bounds(self):
        rng = np.random.default_rng(2046)
        y = rng.integers(0, 2, 300)
        p = np.full(y.size, 0.5)
        w = estimate_weights(y, p, np.arange(y.size) % 3, np.column_stack([y, 1 - y]))
        self.assertTrue(np.all((0 <= w) & (w <= 1)))
        self.assertGreater(w[0], w[1])

    def test_reject_bad_submission(self):
        with TemporaryDirectory() as d:
            sub, ref = Path(d) / "sub.csv", Path(d) / "test.csv"
            ref.write_text("id,song_id\n1,xxx\n2,yyy\n")
            for body in ("1,0.4\n", "1,0.5\n2,nan\n", "2,0.2\n1,0.4\n", "1,1.3\n2,0\n"):
                sub.write_text("id,target\n" + body)
                with self.assertRaises(ValueError):
                    verify(sub, ref)


if __name__ == "__main__":
    unittest.main()
