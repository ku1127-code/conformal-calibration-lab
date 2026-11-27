# Conformal Calibration Lab

Small, dependency-light experiments comparing **expected calibration error (ECE)**,
**temperature scaling**, and **split conformal prediction sets** on controlled
multi-class synthetic benchmarks.

## Run tests and experiment

```bash
python -m unittest discover -s tests -v
python demo.py
```

## Highlights

- Pure-Python implementation of softmax temperature scaling via golden-section search on NLL.
- Exact finite-sample split conformal quantile `ceil((n + 1)(1 - alpha)) / n`.
- Reproducible reliability and empirical-coverage summary across alpha levels.
