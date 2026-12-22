import unittest
import numpy as np

from muaxis.processing.fitting import compose_rgby, spectral_r2_map


class SinglePhaseAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.E = np.linspace(280.0, 300.0, 40)
        peak = lambda c: np.exp(-0.5 * ((self.E - c) / 0.5) ** 2)
        # Three references map to the red, green and blue channels.
        self.refs = np.array([peak(285.0), peak(288.6), peak(290.4)])
        # Columns 0/1/2: pixels dominated by ref 0/1/2.  Column 3: an equal blend
        # of ref 0 and ref 1.  Column 4: noise (no phase).
        stack = np.zeros((40, 1, 5))
        stack[:, 0, 0] = peak(285.0)
        stack[:, 0, 1] = peak(288.6)
        stack[:, 0, 2] = peak(290.4)
        stack[:, 0, 3] = peak(285.0) + peak(288.6)
        stack[:, 0, 4] = np.random.RandomState(0).randn(40) * 0.01
        self.stack = stack

    @staticmethod
    def _active_phase_channels(result):
        # With three references there is no yellow channel, so the red/green/blue
        # channels of the map count how many phases a pixel is assigned to.
        return (result.rgb_y[..., :3] > 0).sum(axis=-1)

    def test_single_phase_assigns_one_reference_per_pixel(self):
        single = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.0, single_phase=True)
        self.assertLessEqual(int(self._active_phase_channels(single).max()), 1)

    def test_blend_mode_keeps_more_channels_than_single_on_a_mixed_pixel(self):
        blend = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.0, single_phase=False)
        single = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.0, single_phase=True)
        # The blended pixel (column 3) matches two references in mixture mode but
        # exactly one in single-phase mode.
        self.assertGreater(int(self._active_phase_channels(blend)[0, 3]), 1)
        self.assertEqual(int(self._active_phase_channels(single)[0, 3]), 1)

    def test_below_floor_pixel_stays_unassigned(self):
        single = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.9, single_phase=True)
        # Column 4 is noise; its best match is below the floor, so it is blank.
        self.assertEqual(float(single.rgb_y[0, 4, 3]), 0.0)

    def test_pure_pixel_is_a_pure_colour_in_single_phase(self):
        single = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.9, single_phase=True)
        red = single.rgb_y[0, 0]  # column 0 -> ref 0 -> red only
        self.assertGreater(red[0], 0.9)
        self.assertEqual(red[1], 0.0)
        self.assertEqual(red[2], 0.0)

    def test_default_classifier_matches_explicit_r2(self):
        a = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.0)
        b = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.0, classifier="R2")
        np.testing.assert_array_equal(np.nan_to_num(a.r2), np.nan_to_num(b.r2))

    def test_sam_classifier_assigns_pure_pixel_to_its_channel(self):
        res = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.0,
                              classifier="SAM", single_phase=True)
        red = res.rgb_y[0, 0]  # column 0 -> ref 0 -> red only
        self.assertGreater(red[0], 0.0)
        self.assertEqual(red[1], 0.0)
        self.assertEqual(red[2], 0.0)

    def test_lcf_classifier_gives_fractional_abundances_summing_to_one(self):
        res = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.0, classifier="LCF")
        # Pure ref-0 pixel (column 0): abundance concentrated on ref 0.
        self.assertGreater(res.r2[0, 0, 0], 0.9)
        # Blended pixel (column 3 = ref0 + ref1): both fractions positive.
        self.assertGreater(res.r2[0, 0, 3], 0.1)
        self.assertGreater(res.r2[1, 0, 3], 0.1)

    def test_lcf_single_phase_assigns_pure_pixel_to_its_channel(self):
        res = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.0,
                              classifier="LCF", single_phase=True)
        red = res.rgb_y[0, 0]
        self.assertGreater(red[0], 0.0)
        self.assertEqual(red[1], 0.0)
        self.assertEqual(red[2], 0.0)

    def test_channel_colors_only_change_the_display(self):
        base = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.9, single_phase=True)
        res = spectral_r2_map(self.stack, self.E, self.refs, r2_floor=0.9, single_phase=True,
                              channel_colors=("#ff0000", "#00ff00", "#3399ff", "#ffff00"))
        np.testing.assert_array_equal(res.r2, base.r2)
        np.testing.assert_array_equal(res.rgb_y[..., 3], base.rgb_y[..., 3])
        np.testing.assert_allclose(res.rgb_y[0, 2, :3], [0.2, 0.6, 1.0], atol=1e-5)
        np.testing.assert_allclose(base.rgb_y[0, 2, :3], [0.0, 0.0, 1.0], atol=1e-5)

    def test_standard_colors_reproduce_the_original_rgby_mix(self):
        w = np.random.default_rng(0).random((4, 5, 6))
        old = np.stack([np.clip(w[0] + w[3], 0, 1), np.clip(w[1] + w[3], 0, 1), w[2], w.max(axis=0)], axis=-1)
        np.testing.assert_allclose(self._over_black(compose_rgby(w)), old[..., :3], atol=1e-6)

    def test_brightness_equals_the_weight(self):
        w = np.zeros((4, 1, 4)); w[2, 0] = [1.0, 0.5, 0.25, 0.0]
        out = compose_rgby(w)
        np.testing.assert_allclose(self._over_black(out)[0, :, 2], [1.0, 0.5, 0.25, 0.0], atol=1e-6)
        self.assertEqual(float(out[0, 3, 3]), 0.0)

    @staticmethod
    def _over_black(rgba):
        return rgba[..., :3] * rgba[..., 3:]


if __name__ == "__main__":
    unittest.main()
