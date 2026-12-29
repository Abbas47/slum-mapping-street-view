"""Train a network with the settings of the paper.

    python -m slum_mapping.train DATA --fusion 2 --out fusion2.keras
"""
import argparse

from . import data, network


def fusion_option(text):
    return {"none": None, "stacked": "stacked"}.get(text) if not text.isdigit() else int(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="folder with raw_image, raw_gfm and ground_truth")
    p.add_argument("--fusion", default="2", choices=["none", "stacked", "1", "2", "3", "4", "5"])
    p.add_argument("--epochs", type=int, help="default: 300 for FCN-DK6, 400 with street view")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--areas", nargs="+", default=data.TRAIN_AREAS)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import keras
    fusion = fusion_option(a.fusion)
    image, features, target = data.training_set(a.data, a.areas)
    model = network.build(fusion, image.shape[-1], features.shape[-1])
    model.compile(keras.optimizers.SGD(1e-5, momentum=0.9), "binary_crossentropy", metrics=["accuracy"])
    model.fit(image if fusion is None else [image, features], target, batch_size=a.batch,
              epochs=a.epochs or (300 if fusion is None else 400), validation_split=0.3, verbose=2,
              callbacks=[keras.callbacks.EarlyStopping("val_accuracy", patience=10)])
    model.save(a.out)


if __name__ == "__main__":
    main()
