"""Calibration metrics, temperature scaling, and split conformal prediction."""
from __future__ import annotations
import math
import random
from typing import List, Sequence, Tuple


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [z / temperature for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def nll_loss(logits_list: Sequence[Sequence[float]], labels: Sequence[int], temperature: float = 1.0) -> float:
    total = 0.0
    for logits, y in zip(logits_list, labels):
        probs = softmax(logits, temperature)
        total -= math.log(max(probs[y], 1e-15))
    return total / len(labels)


def fit_temperature(logits_list: Sequence[Sequence[float]], labels: Sequence[int], lo: float = 0.1, hi: float = 8.0, iters: int = 50) -> float:
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    a, b = lo, hi
    for _ in range(iters):
        c = b - (b - a) / phi
        d = a + (b - a) / phi
        if nll_loss(logits_list, labels, c) < nll_loss(logits_list, labels, d):
            b = d
        else:
            a = c
    return 0.5 * (a + b)


def expected_calibration_error(probs_list: Sequence[Sequence[float]], labels: Sequence[int], n_bins: int = 10) -> float:
    bins = [[] for _ in range(n_bins)]
    for probs, y in zip(probs_list, labels):
        conf = max(probs)
        pred = max(range(len(probs)), key=lambda i: probs[i])
        idx = min(int(conf * n_bins), n_bins - 1)
        bins[idx].append((conf, 1.0 if pred == y else 0.0))
    n = len(labels)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return ece


def split_conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    n = len(scores)
    if n == 0:
        raise ValueError("calibration set cannot be empty")
    ordered = sorted(scores)
    rank = math.ceil((n + 1) * (1.0 - alpha))
    idx = min(max(rank - 1, 0), n - 1)
    return ordered[idx]


def conformal_predict_sets(probs_list: Sequence[Sequence[float]], qhat: float) -> List[List[int]]:
    sets = []
    for probs in probs_list:
        pred_set = [c for c, p in enumerate(probs) if (1.0 - p) <= qhat]
        sets.append(pred_set)
    return sets


def synthetic_overconfident_benchmark(n: int = 1200, n_classes: int = 5, scale: float = 2.4, seed: int = 42) -> Tuple[List[List[float]], List[int]]:
    rng = random.Random(seed)
    logits_list, labels = [], []
    for _ in range(n):
        true_logits = [rng.gauss(0.0, 1.1) for _ in range(n_classes)]
        true_probs = softmax(true_logits, 1.0)
        u = rng.random()
        acc = 0.0
        y = n_classes - 1
        for c, p in enumerate(true_probs):
            acc += p
            if u <= acc:
                y = c
                break
        logits_list.append([z * scale for z in true_logits])
        labels.append(y)
    return logits_list, labels
