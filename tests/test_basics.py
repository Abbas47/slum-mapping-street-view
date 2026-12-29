import numpy as np
import pytest

from slum_mapping import data, metrics
from slum_mapping.street_view import reduce_features


def test_patches_keep_every_pixel_in_place():
    tile = np.arange(6 * 9 * 2).reshape(6, 9, 2)
    p = data.patches(tile, 3)
    assert p.shape == (6, 3, 3, 2)
    assert (p[1] == tile[:3, 3:6]).all() and (p[5] == tile[3:, 6:]).all()


def test_display_does_not_change_the_image():
    image = np.random.default_rng(0).integers(0, 2047, (20, 20, 4)).astype("float32")
    before = image.copy()
    shown = data.for_display(image)
    assert (image == before).all()
    assert shown.shape == (20, 20, 3) and 0 <= shown.min() and shown.max() <= 1


def test_one_hot_puts_slum_in_the_second_layer():
    y = data.one_hot(np.array([[1, 2], [0, 2]]))
    assert y[..., 1].tolist() == [[0, 1], [0, 1]] and (y.sum(-1) == 1).all()


def test_scores_with_known_counts():
    reference = np.array([[2, 2, 2, 1], [1, 1, 1, 1]])
    predicted = np.array([[2, 2, 1, 2], [1, 1, 1, 1]])
    counts = metrics.confusion(predicted, reference)
    assert counts.tolist() == [2, 1, 1, 4]
    s = metrics.scores(counts)
    assert s["precision"] == pytest.approx(200 / 3) and s["recall"] == pytest.approx(200 / 3)
    assert s["f1"] == pytest.approx(200 / 3) and s["iou"] == 50


def test_scores_give_the_published_vgg16_row():
    s = metrics.scores([3033, 1517, 919, 2435])
    assert [round(s[k], 2) for k in ("precision", "recall", "f1", "iou")] == [66.66, 76.75, 71.35, 55.46]


def test_no_slum_predicted_gives_nan_precision():
    s = metrics.scores([0, 0, 5, 5])
    assert np.isnan(s["precision"]) and s["recall"] == 0 and s["f1"] == 0


def test_principal_components():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 2)) @ rng.normal(size=(2, 10)) + 5
    values, kept = reduce_features(x, 2)
    assert values.shape == (200, 2) and kept == pytest.approx(1)
    assert np.cov(values.T)[0, 1] == pytest.approx(0, abs=1e-9)
