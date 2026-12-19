import random
import unittest
from unittest.mock import patch

import numpy as np

from RWNet.dataloaders.common import get_patch_lr


class PairedCropTest(unittest.TestCase):
    def setUp(self):
        self.lr = np.arange(8 * 12).reshape(8, 12, 1)

    def test_crops_preserve_pixel_registration(self):
        for scale in (2, 4, 8):
            with self.subTest(scale=scale), patch("RWNet.dataloaders.common.random", random.Random(7)):
                depth = self.lr.repeat(scale, axis=0).repeat(scale, axis=1)
                image = np.repeat(depth, 3, axis=2)
                for _ in range(16):
                    rgb, gt, lr = get_patch_lr(image, depth, self.lr, 4 * scale, scale)
                    np.testing.assert_array_equal(rgb[..., :1], gt)
                    np.testing.assert_array_equal(gt, lr.repeat(scale, axis=0).repeat(scale, axis=1))

    def test_last_grid_position_is_reachable(self):
        scale = 4
        depth = self.lr.repeat(scale, axis=0).repeat(scale, axis=1)
        size = 4 * scale
        with patch("RWNet.dataloaders.common.random.randrange", side_effect=lambda stop: stop - 1):
            _, gt, lr = get_patch_lr(depth, depth, self.lr, size, scale)
        np.testing.assert_array_equal(gt, depth[-size:, -size:])
        np.testing.assert_array_equal(lr, self.lr[-4:, -4:])
