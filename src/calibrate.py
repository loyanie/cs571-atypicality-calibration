"""Atypicality recalibration, Qin et al. (2024), Equation 3:

    CC = C * (1/K) * sum_k exp(A_k - 1)

C is the model's confidence in [0, 1], A_k are atypicality scores in [0, 1]
(1 = typical). Atypical Scenario has K = 1. With no scores (or all scores 1),
the confidence is unchanged.
"""
import math


def recalibrate(confidence, scores):
    if confidence is None:
        return None
    if not scores:                      # nothing to adjust with: keep C (A = 1)
        return confidence
    return confidence * sum(math.exp(a - 1) for a in scores) / len(scores)
