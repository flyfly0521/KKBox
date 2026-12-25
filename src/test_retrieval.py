"""Small, deterministic, label-free checks for retrieval and identity exclusions."""

import unittest

import numpy as np
from playlist import layout
from retrieve import check_slots, retrieve


def search(u, s, e, workers=3):
    u, s, e = [np.asarray(x, dtype="i") for x in (u, s, e)]
    inv, (ix, user, song, entry, run, begin, end, by_song, ptr, sizes) = layout(u, s, e)
    meta = np.zeros(int(s.max()) + 1, dtype="i")
    ids, rel = retrieve.py_func(
        ix, song, entry, run, begin, end, by_song, ptr, sizes, meta, meta, meta, workers
    )
    check_slots(ix, run, inv, user, ids, rel)
    return ids, rel


class EpisodeRetrieval(unittest.TestCase):
    def test_empty(self):
        slots, x = search([1, 2, 1, 2], [1, 1, 2, 2], [3, 3, 3, 3])
        self.assertFalse(slots.any())
        self.assertFalse(x.any())

    def test_directed_gap_from_two_peers(self):
        # Listener 1 hears B / A,C. Listener 2 supplies A->B and listener 3 supplies B->C.
        slots, x = search([1, 1, 1, 2, 2, 3, 3], [2, 1, 3, 1, 2, 2, 3], [1, 2, 2, 3, 3, 3, 3])
        self.assertEqual(slots[0].tolist(), [0, 0, 2, 0])
        self.assertGreater(x[0, 2, 15], 0)
        self.assertTrue((slots[3:] == 0).all())

    def test_no_self_votes(self):
        slots, x = search([1, 1, 1], [2, 1, 3], [1, 2, 2])
        self.assertEqual(slots[0, 2], 2)
        self.assertTrue((x[:, :, 9:] == 0).all())

    def test_distant_alternative(self):
        slots, x = search([1] * 56, np.arange(1, 57), [1, 2] * 28)
        self.assertTrue((slots[0, 2:] != 0).all())
        self.assertTrue(x[0, 3, 1] > 0)
        self.assertTrue(x[-1, 1, 1] > 0)

    def test_worker_partition(self):
        u = [3, 4, 1, 3, 4, 1, 3, 4, 1]
        s = [1, 1, 2, 2, 2, 1, 3, 3, 3]
        e = [1, 1, 1, 1, 1, 2, 1, 1, 2]
        a, b = search(u, s, e, 1)
        c, d = search(u, s, e, 4)
        np.testing.assert_equal(a, c)
        np.testing.assert_equal(b, d)


if __name__ == "__main__":
    unittest.main()
