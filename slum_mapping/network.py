"""FCN-DK6 and the versions that join street view features to it.

Adapted from https://github.com/resingm/field-boundary-delineation (GPL-3.0).
"""
import keras
from keras import layers


def build(fusion=None, bands=4, feature_bands=32, classes=2, size=None):
    """Build a network.

    fusion=None       FCN-DK6, satellite image only
    fusion="stacked"  FCN-DK6-i, both inputs joined before the first block
    fusion=1 to 5     Modified FCN-DK6, features joined after that block
    """
    if fusion not in (None, "stacked", 1, 2, 3, 4, 5):
        raise ValueError("fusion must be None, 'stacked' or 1 to 5")
    image = keras.Input((size, size, bands), name="image")
    inputs, x = [image], image
    if fusion is not None:
        features = keras.Input((size, size, feature_bands), name="features")
        inputs.append(features)
    if fusion == "stacked":
        x = layers.Concatenate()([x, features])
    for block in range(1, 7):
        x = layers.ZeroPadding2D(2 * block)(x)
        x = layers.Conv2D(16 if block == 1 else 32, 5, dilation_rate=block)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(negative_slope=0.1)(x)
        x = layers.ZeroPadding2D(2 * block)(x)
        x = layers.MaxPooling2D(4 * block + 1, strides=1)(x)
        if fusion == block:
            x = layers.Concatenate()([x, features])
    x = layers.Conv2D(classes, 1)(x)
    x = layers.Dropout(0.25)(x)
    return keras.Model(inputs, layers.Softmax()(x))
