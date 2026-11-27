import unittest
from calibration import (
    conformal_predict_sets,
    expected_calibration_error,
    fit_temperature,
    nll_loss,
    softmax,
    split_conformal_quantile,
    synthetic_overconfident_benchmark,
)

class TestCalibration(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        p = softmax([1.0, 2.0, -0.5], 1.5)
        self.assertAlmostEqual(sum(p), 1.0, places=9)
        self.assertTrue(all(x > 0 for x in p))

    def test_temperature_scaling_reduces_nll_and_ece(self):
        logits, labels = synthetic_overconfident_benchmark(n=900, scale=2.6, seed=7)
        t = fit_temperature(logits[:300], labels[:300])
        self.assertGreater(t, 1.5)
        raw_nll = nll_loss(logits[300:], labels[300:], 1.0)
        cal_nll = nll_loss(logits[300:], labels[300:], t)
        self.assertLess(cal_nll, raw_nll)
        raw_ece = expected_calibration_error([softmax(z, 1.0) for z in logits[300:]], labels[300:])
        cal_ece = expected_calibration_error([softmax(z, t) for z in logits[300:]], labels[300:])
        self.assertLess(cal_ece, raw_ece)

    def test_split_conformal_coverage_guarantee(self):
        logits, labels = synthetic_overconfident_benchmark(n=1200, scale=1.0, seed=11)
        cal_scores = [1.0 - softmax(z)[y] for z, y in zip(logits[:400], labels[:400])]
        q = split_conformal_quantile(cal_scores, alpha=0.1)
        sets = conformal_predict_sets([softmax(z) for z in logits[400:]], q)
        cov = sum(1 for s, y in zip(sets, labels[400:]) if y in s) / len(sets)
        self.assertGreaterEqual(cov, 0.86)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            softmax([1.0, 2.0], 0.0)
        with self.assertRaises(ValueError):
            split_conformal_quantile([0.1, 0.2], 1.0)
        with self.assertRaises(ValueError):
            split_conformal_quantile([], 0.1)

if __name__ == '__main__':
    unittest.main()
