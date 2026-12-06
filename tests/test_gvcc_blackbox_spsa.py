import unittest

import numpy as np
import torch

from exp_flf2v.optimize_gvcc_blackbox_spsa import (
    lift_control, make_delta, project_pixels,
)


class NativeSPSATest(unittest.TestCase):
    def test_control_is_lifted_to_native_gop(self):
        control = torch.zeros((1, 3, 5, 24, 40))
        lifted = lift_control(control)
        self.assertEqual(tuple(lifted.shape), (33, 3, 720, 1280))

    def test_projection_obeys_pixel_bound(self):
        value = torch.tensor([-8., -1., 0., 1., 8.])
        self.assertTrue(torch.equal(project_pixels(value, 4), torch.tensor([-4., -1., 0., 1., 4.])))

    def test_materialized_delta_is_pixel_quantized_and_bounded(self):
        original = np.full((33, 720, 1280, 3), .5, dtype=np.float32)
        control = torch.ones((1, 3, 5, 24, 40))
        delta = make_delta(original, control)
        self.assertEqual(delta.shape, original.shape)
        self.assertLessEqual(float(np.abs(delta).max()), 4 / 255 + 1e-6)
        self.assertTrue(np.allclose(delta * 255, np.rint(delta * 255), atol=1e-4))


if __name__ == '__main__':
    unittest.main()
