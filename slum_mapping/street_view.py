"""Street view part: retrain VGG16-Places365, then turn each photo into 32 numbers.

    python -m slum_mapping.street_view train PHOTOS --places WEIGHTS.h5 --out vgg16.keras
    python -m slum_mapping.street_view features PHOTOS vgg16.keras --out features.csv

PHOTOS holds train, validate and test folders for `train`, or photo folders for
`features`. Photos are named POINT_DIRECTION.jpg, such as 5575_90.jpg.
The Places365 weights come from https://github.com/GKalliatakis/Keras-VGG16-places365
(file ending in "_notop.h5").
"""
import argparse
from pathlib import Path

import numpy as np

SIZE = 224
CLASSES = ["slum", "nonslum"]


def build(places=None):
    """VGG16 with frozen Places365 blocks and a new classifier."""
    import keras
    from keras import layers
    base = keras.applications.VGG16(include_top=False, weights=None, input_shape=(SIZE, SIZE, 3))
    if places:
        base.load_weights(places)
    base.trainable = False
    x = layers.Flatten()(base.output)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dense(128, activation="relu", name="features")(x)
    x = layers.Dropout(0.5)(x)
    return keras.Model(base.input, layers.Dense(2, activation="sigmoid")(x))


def train(photos, places, out, epochs=200):
    import keras
    import tensorflow as tf
    from keras import layers

    def photos_from(part):
        d = keras.utils.image_dataset_from_directory(
            Path(photos) / part, label_mode="categorical", class_names=CLASSES,
            image_size=(SIZE, SIZE), batch_size=64, interpolation="nearest", shuffle=part == "train")
        return d.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    vary = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomShear(0.0035, 0.0)])
    model = build(places)
    model.compile(keras.optimizers.SGD(1e-4, momentum=0.9), "binary_crossentropy", metrics=["accuracy"])
    model.fit(photos_from("train").map(lambda x, y: (vary(x, training=True), y)),
              validation_data=photos_from("validate"), epochs=epochs, verbose=2,
              callbacks=[keras.callbacks.EarlyStopping("val_accuracy", patience=10)])
    model.save(out)


def reduce_features(values, count=32):
    """Principal component analysis. Returns the new values and the variance kept (0 to 1)."""
    centred = values - values.mean(0)
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    # Fix the sign of each component so that repeated runs agree.
    sign = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(1)])
    return (u * s * sign)[:, :count], float((s[:count] ** 2).sum() / (s ** 2).sum())


def extract(model, files, batch=64):
    """128 numbers per photo from the last hidden layer, scaled to length 1."""
    import keras
    head = keras.Model(model.input, model.get_layer("features").output)
    out = []
    for i in range(0, len(files), batch):
        photos = np.stack([keras.utils.img_to_array(keras.utils.load_img(f, target_size=(SIZE, SIZE)))
                           for f in files[i:i + batch]])
        out.append(head.predict(keras.applications.vgg16.preprocess_input(photos), verbose=0))
    out = np.concatenate(out)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def features(photos, model, out, count=32):
    import keras
    files = sorted(Path(photos).rglob("*.jpg"))
    if len(files) < count:
        raise ValueError(f"Need at least {count} photos, found {len(files)}")
    values, kept = reduce_features(extract(keras.models.load_model(model), files), count)
    with open(out, "w", encoding="utf-8") as f:
        f.write("photo," + ",".join(f"feature{i}" for i in range(count)) + "\n")
        for name, row in zip(files, values):
            f.write(name.stem + "," + ",".join(f"{v:.6g}" for v in row) + "\n")
    print(f"{len(files)} photos, {count} features, {100 * kept:.1f}% of the variance kept")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    t = sub.add_parser("train")
    t.add_argument("photos")
    t.add_argument("--places", required=True, help="Places365 weights file")
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--out", required=True)
    e = sub.add_parser("features")
    e.add_argument("photos")
    e.add_argument("model")
    e.add_argument("--out", required=True)
    a = p.parse_args()
    if a.step == "train":
        train(a.photos, a.places, a.out, a.epochs)
    else:
        features(a.photos, a.model, a.out)


if __name__ == "__main__":
    main()
