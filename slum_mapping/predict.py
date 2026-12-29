"""Map slums on the test tiles and score the result.

    python -m slum_mapping.predict DATA fusion2.keras --maps maps
"""
import argparse
from pathlib import Path

import numpy as np

from . import data, metrics


def predict(model, image, features):
    inputs = image[None] if len(model.inputs) == 1 else [image[None], features[None]]
    return (model.predict(inputs, verbose=0)[0].argmax(-1) + 1).astype("uint8")


def save_map(path, labels, like):
    """Write the map with the position and coordinate system of the input tile."""
    import rasterio
    with rasterio.open(like) as src:
        profile = dict(driver="GTiff", height=labels.shape[0], width=labels.shape[1], count=1,
                       dtype="uint8", crs=src.crs, transform=src.transform, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(labels, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("model")
    p.add_argument("--areas", nargs="+", default=data.TEST_AREAS)
    p.add_argument("--maps", type=Path, help="folder for the predicted maps")
    a = p.parse_args()
    import keras
    model = keras.models.load_model(a.model)
    total = np.zeros(4, dtype="int64")
    for area in a.areas:
        image, features, reference = data.load_area(a.data, area)
        labels = predict(model, image, features)
        counts = metrics.confusion(labels, reference)
        total += counts
        show(area, counts)
        if a.maps:
            a.maps.mkdir(parents=True, exist_ok=True)
            save_map(a.maps / f"{area}.tif", labels, Path(a.data) / "raw_image" / f"{area}.tif")
    show("all", total)


def show(name, counts):
    print(name, " ".join(f"{k} {v:.2f}" for k, v in metrics.scores(counts).items()))


if __name__ == "__main__":
    main()
