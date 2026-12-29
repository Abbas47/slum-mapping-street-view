"""Read the image tiles and cut them into training patches."""
from pathlib import Path

import numpy as np

# Tiles used for training and testing in the paper.
TRAIN_AREAS = ("area1", "area2", "area4", "area6", "area8", "area9", "area11",
               "area13", "area14", "area10")
TEST_AREAS = ("area3", "area12")
PATCH = 125
OTHER, SLUM = 1, 2          # values in the reference maps


def read_tif(path):
    """Return a GeoTIFF as rows x columns x bands."""
    import rasterio
    with rasterio.open(path) as src:
        return np.moveaxis(src.read(), 0, -1)


def load_area(folder, area):
    """Satellite image, street view feature maps and reference map of one tile."""
    folder = Path(folder)
    image = read_tif(folder / "raw_image" / f"{area}.tif").astype("float32")
    features = read_tif(folder / "raw_gfm" / f"{area}.tif").astype("float32")
    labels = read_tif(folder / "ground_truth" / f"{area}.tif")[..., 0]
    if not image.shape[:2] == features.shape[:2] == labels.shape:
        raise ValueError(f"{area}: image, features and labels differ in size")
    return image, features, labels


def patches(tile, size=PATCH):
    """Cut a tile into square patches that do not overlap."""
    rows, cols = tile.shape[0] // size, tile.shape[1] // size
    tile = tile[:rows * size, :cols * size]
    tile = tile.reshape(rows, size, cols, size, -1).swapaxes(1, 2)
    return tile.reshape(rows * cols, size, size, -1)


def one_hot(labels):
    """Two layers per pixel: other land, slum."""
    return np.stack([labels != SLUM, labels == SLUM], axis=-1).astype("float32")


def training_set(folder, areas=TRAIN_AREAS):
    images, features, targets = [], [], []
    for area in areas:
        image, feature, label = load_area(folder, area)
        images.append(patches(image))
        features.append(patches(feature))
        targets.append(one_hot(patches(label)[..., 0]))
    return np.concatenate(images), np.concatenate(features), np.concatenate(targets)


def for_display(image):
    """Red, green, blue picture with stretched contrast. The input is not changed."""
    rgb = image[..., [2, 1, 0]].astype("float32")
    low, high = np.percentile(rgb, (2, 98), axis=(0, 1))
    return np.clip((rgb - low) / np.maximum(high - low, 1e-6), 0, 1)
