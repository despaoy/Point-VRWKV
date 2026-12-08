"""Small synthetic checks, no renders or model download required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baseline import DOMAINS, fit, read, scores, v1_rows


class BaselineTests(unittest.TestCase):
    def test_frozen_membership(self):
        rows = [{"point_row": str(i)} for i in [666, 667, 668]]
        self.assertEqual(v1_rows("shapenet", "test", rows), rows[::2])
        self.assertEqual(v1_rows("shapenet", "train", rows), rows)
        self.assertEqual(v1_rows("scannet", "test", rows), rows)

    def test_identical_views_and_view_order(self):
        x = np.eye(10)
        heads = fit([(x, np.arange(10), np.arange(10))] * 2)
        v = np.repeat(x[:, None, :], 12, axis=1)
        np.testing.assert_array_equal(scores(heads, x, v).argmax(1), np.arange(10))
        v[:, 1] = np.roll(x, 1, axis=0)
        np.testing.assert_allclose(scores(heads, x, v), scores(heads, x, v[:, ::-1]), atol=1e-10)

    def test_test_cache_without_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v = np.zeros((2, 12, 1024), dtype="f")
            v[:, 0, 1] = 1
            v[:, 1:, 0] = 1
            area = np.ones((2, 12), dtype="f")
            area[:, 0] = 11
            for j in range(2):
                np.savez(root / f"modelnet_test_{j}.npz", rows=[0, 2], cls=v, area=area)
                if j == 0:
                    x, ids, _ = read(root, root, DOMAINS[0], "test")
                    np.testing.assert_allclose(x[:, :2], np.full((2, 2), 1 / np.sqrt(2)))
                    np.testing.assert_array_equal(ids, [0, 2])
                else:
                    with self.assertRaises(ValueError):
                        read(root, root, DOMAINS[0], "test")


if __name__ == "__main__":
    unittest.main()
