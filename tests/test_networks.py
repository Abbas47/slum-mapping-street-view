import subprocess
import sys

import numpy as np
import pytest

keras = pytest.importorskip("keras")
from slum_mapping import data, network, street_view

# Input channels of each 5 x 5 convolution, by where street view is joined.
CHANNELS = {None: [4, 16, 32, 32, 32, 32], "stacked": [36, 16, 32, 32, 32, 32],
            1: [4, 48, 32, 32, 32, 32], 2: [4, 16, 64, 32, 32, 32], 3: [4, 16, 32, 64, 32, 32],
            4: [4, 16, 32, 32, 64, 32], 5: [4, 16, 32, 32, 32, 64]}


@pytest.mark.parametrize("fusion", CHANNELS)
def test_street_view_joins_at_the_right_block(fusion):
    model = network.build(fusion)
    kernels = [l.kernel.shape for l in model.layers if isinstance(l, keras.layers.Conv2D)]
    assert [k[2] for k in kernels[:6]] == CHANNELS[fusion]
    x = [np.random.rand(1, 40, 56, b).astype("float32") for b in (4, 32)]
    y = model.predict(x[0] if fusion is None else x, verbose=0)
    assert y.shape == (1, 40, 56, 2) and np.allclose(y.sum(-1), 1, atol=1e-5)


def test_each_output_pixel_sees_169_pixels():
    model = network.build(None)
    a = np.random.default_rng(0).random((1, 260, 260, 4)).astype("float32")
    b = a.copy()
    b[0, 130, 130] += 50
    changed = np.argwhere(np.abs(model.predict(a, verbose=0) - model.predict(b, verbose=0)).max(-1)[0] > 0)
    assert np.abs(changed - 130).max() <= 84


def test_wrong_fusion_is_refused():
    with pytest.raises(ValueError):
        network.build(6)


def test_vgg16_layout():
    model = street_view.build()
    assert model.get_layer("features").units == 128 and model.output_shape == (None, 2)
    assert len(model.trainable_weights) == 6        # only the new classifier


def write(path, array):
    import rasterio
    from rasterio.transform import from_origin
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
                       count=array.shape[2], dtype=array.dtype, crs="EPSG:32748",
                       transform=from_origin(690000, 9320000, 0.4, 0.4)) as dst:
        dst.write(np.moveaxis(array, -1, 0))


def test_train_and_predict_from_the_command_line(tmp_path):
    import rasterio
    rng = np.random.default_rng(3)
    for area in ("area1", "area3"):
        slum = np.zeros((250, 250), bool)
        slum[:, 125:] = True
        write(tmp_path / "raw_image" / f"{area}.tif",
              (rng.integers(0, 200, (250, 250, 4)) + 800 * slum[..., None]).astype("int16"))
        write(tmp_path / "raw_gfm" / f"{area}.tif", rng.normal(0, .1, (250, 250, 32)).astype("float32"))
        write(tmp_path / "ground_truth" / f"{area}.tif", np.where(slum, 2, 1).astype("uint8")[..., None])
    model = tmp_path / "m.keras"
    run = lambda *a: subprocess.run([sys.executable, "-m", *map(str, a)], check=True, capture_output=True, text=True).stdout
    run("slum_mapping.train", tmp_path, "--fusion", 2, "--epochs", 1, "--batch", 2, "--areas", "area1", "--out", model)
    out = run("slum_mapping.predict", tmp_path, model, "--areas", "area3", "--maps", tmp_path / "maps")
    assert "area3 precision" in out
    with rasterio.open(tmp_path / "maps" / "area3.tif") as src:
        assert src.crs.to_epsg() == 32748 and src.res == (0.4, 0.4)
        assert set(np.unique(src.read(1))) <= {data.OTHER, data.SLUM}


def test_photo_features_file(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(5)
    for i in range(34):
        Image.fromarray(rng.integers(0, 255, (64, 64, 3)).astype("uint8")).save(tmp_path / f"{i}_90.jpg")
    street_view.build().save(tmp_path / "v.keras")
    street_view.features(tmp_path, tmp_path / "v.keras", tmp_path / "f.csv")
    lines = (tmp_path / "f.csv").read_text().splitlines()
    assert len(lines) == 35 and len(lines[1].split(",")) == 33


def test_photo_training_runs(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(6)
    for part in ("train", "validate"):
        for name in street_view.CLASSES:
            folder = tmp_path / part / name
            folder.mkdir(parents=True)
            for i in range(2):
                Image.fromarray(rng.integers(0, 255, (64, 64, 3)).astype("uint8")).save(folder / f"{i}_0.jpg")
    street_view.train(tmp_path, None, tmp_path / "v.keras", epochs=1)
    assert keras.models.load_model(tmp_path / "v.keras").output_shape == (None, 2)
