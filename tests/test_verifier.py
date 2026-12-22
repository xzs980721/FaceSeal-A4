import unittest
import numpy as np
from faceseal.verifier import release, verify


class Checks(unittest.TestCase):
    def test_formats(self):
        x = np.random.default_rng(1).normal(size=(8, 192))
        for profile in ["legacy240", "crc16"]:
            g = 40.0 * release(x, profile) - 20.0
            for seed in range(20261119, 20261124):
                regions, image, ok = verify(x, g, profile, seed)
                self.assertFalse(regions.any() or image.any())
                self.assertTrue(ok.all())
            g[:, -1] *= -1
            self.assertFalse(verify(x, g, "unknown")[2].any())
            if profile == "crc16":
                self.assertFalse(verify(x, g, profile)[2].any())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            verify(np.zeros((1, 192)), np.zeros((1, 257)))
