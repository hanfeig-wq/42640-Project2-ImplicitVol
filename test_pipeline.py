"""Small checks for geometry, validity masks, copying and aggregation. No scans needed."""
import unittest

import numpy as np

from evaluate import gaussian_grid, nearest_frames, window_sums
from prepare_data import SAMPLE_SHAPE, coords_for
from report import REFERENCE, build_table


class PipelineTest(unittest.TestCase):
    def test_reference(self):
        rows = build_table(REFERENCE)
        self.assertEqual([r["frames"] for r in rows], [16, 15, 18, 300, 326, 297])
        self.assertEqual([r["implicit_96000"] for r in rows],
                         ["0.601", "0.510", "0.441", "0.258", "0.410", "0.322"])

    def test_shared_windows(self):
        image = np.arange(42, dtype=float).reshape(6, 7)
        mask = np.ones_like(image, dtype=bool)
        mask[0, 0] = False
        other = image.copy()
        other[0, 0] = np.nan
        n, sums = window_sums(image, [other, image, image], mask)
        self.assertEqual(n, 5)
        np.testing.assert_allclose(sums, [5, 5, 5], atol=1e-9)
        mask[2, :] = False
        self.assertEqual(window_sums(image, [other], mask), (0, [0.]))

    def test_pose_and_support(self):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[:, :3, 3] = [1., -2., 3.]
        poses[1, 2, 3] += 6.
        spacing = np.array([.25, .25])
        xyz = coords_for(poses, spacing)
        np.testing.assert_allclose(xyz[0, 0], [1., -2., 3.])
        np.testing.assert_allclose(xyz[1, -1], [98., 192., 9.])
        grid, origin = gaussian_grid(np.full((2, *SAMPLE_SHAPE), 43, np.uint8), poses, spacing)
        np.testing.assert_array_equal(origin, [1., -2., 3.])
        self.assertTrue(np.isnan(grid[:, :, 3]).all())
        np.testing.assert_allclose(grid[np.isfinite(grid)], 43.)

    def test_frame_copy(self):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[2, 2, 3] = 10.
        source = dict(train_frame_ids=np.array([2, 5, 10]), train_transforms=poses,
                      spacing=np.ones(2))
        target = dict(test_frame_ids=[9], test_transforms=poses[:1], spacing=np.ones(2))
        self.assertEqual(nearest_frames(source, target, True)[0], 2)
        self.assertEqual(nearest_frames(source, target, False)[0], 0)


if __name__ == "__main__":
    unittest.main()
