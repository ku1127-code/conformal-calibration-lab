import json
from calibration import (
    conformal_predict_sets,
    expected_calibration_error,
    fit_temperature,
    nll_loss,
    softmax,
    split_conformal_quantile,
    synthetic_overconfident_benchmark,
)

def main():
    logits, labels = synthetic_overconfident_benchmark(n=1500, n_classes=5, scale=2.5, seed=2026)
    cal_logits, cal_labels = logits[:500], labels[:500]
    test_logits, test_labels = logits[500:], labels[500:]

    raw_probs = [softmax(z, 1.0) for z in test_logits]
    t_star = fit_temperature(cal_logits, cal_labels)
    cal_probs = [softmax(z, t_star) for z in cal_logits]
    test_probs = [softmax(z, t_star) for z in test_logits]

    cal_scores = [1.0 - p[y] for p, y in zip(cal_probs, cal_labels)]
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    conformal = []
    for alpha in alphas:
        qhat = split_conformal_quantile(cal_scores, alpha)
        sets = conformal_predict_sets(test_probs, qhat)
        cov = sum(1 for s, y in zip(sets, test_labels) if y in s) / len(test_labels)
        avg_sz = sum(len(s) for s in sets) / len(sets)
        conformal.append({'alpha': alpha, 'target': 1.0 - alpha, 'coverage': round(cov, 4), 'avg_set_size': round(avg_sz, 3)})

    summary = {
        'fitted_temperature': round(t_star, 4),
        'raw_nll': round(nll_loss(test_logits, test_labels, 1.0), 4),
        'calibrated_nll': round(nll_loss(test_logits, test_labels, t_star), 4),
        'raw_ece': round(expected_calibration_error(raw_probs, test_labels), 4),
        'calibrated_ece': round(expected_calibration_error(test_probs, test_labels), 4),
        'conformal': conformal,
    }
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
