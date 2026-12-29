"""Scores for the slum class, as defined in the paper."""
import numpy as np

from .data import SLUM


def confusion(predicted, reference):
    """True positives, false positives, false negatives, true negatives (slum = positive)."""
    if predicted.shape != reference.shape:
        raise ValueError("Prediction and reference map differ in size")
    p, r = predicted == SLUM, reference == SLUM
    return np.array([(p & r).sum(), (p & ~r).sum(), (~p & r).sum(), (~p & ~r).sum()])


def scores(counts):
    """Precision, recall, F1 and IoU in percent. NaN where nothing can be divided."""
    tp, fp, fn, _ = (float(v) for v in counts)

    def share(a, b):
        return 100 * a / b if b else float("nan")
    return {"precision": share(tp, tp + fp), "recall": share(tp, tp + fn),
            "f1": share(2 * tp, 2 * tp + fp + fn), "iou": share(tp, tp + fp + fn)}
