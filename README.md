# Slum mapping from satellite and street view images

[![tests](https://github.com/Abbas47/slum-mapping-street-view/actions/workflows/tests.yml/badge.svg)](https://github.com/Abbas47/slum-mapping-street-view/actions/workflows/tests.yml)

Code for the paper **[Integrating Remote Sensing and Street View Imagery for Mapping Slums](https://doi.org/10.3390/ijgi11120631)** (Najmi, Gevaert, Kohli, Kuffer and Pratomo, ISPRS International Journal of Geo-Information, 2022), which grew out of my MSc thesis at ITC, University of Twente.

Satellite images show roofs and street patterns. Street view photos show walls, materials and road surfaces. This work tests whether deep learning maps slums better when it sees both, and at which layer of the network the two should be joined. The study area is Jakarta, Indonesia.

## Results

Published scores for the slum class on the two test tiles (Table 3 of the paper, in percent):

| Network | Input | Precision | Recall | F1 | IoU |
|---|---|---:|---:|---:|---:|
| FCN-DK6 | Satellite | 78.22 | 74.42 | 76.28 | 61.65 |
| Places365-VGG16 | Street view | 66.66 | 76.75 | 71.35 | 55.46 |
| FCN-DK6-i | Both, stacked at the input | 77.38 | 75.04 | 76.19 | 61.54 |
| Modified FCN-DK6_1 | Both, joined after block 1 | 74.50 | 70.25 | 72.31 | 56.63 |
| **Modified FCN-DK6_2** | **Both, joined after block 2** | **77.07** | **77.93** | **77.50** | **63.26** |
| Modified FCN-DK6_3 | Both, joined after block 3 | 77.46 | 69.84 | 73.46 | 58.05 |
| Modified FCN-DK6_4 | Both, joined after block 4 | 80.23 | 63.35 | 70.80 | 54.80 |
| Modified FCN-DK6_5 | Both, joined after block 5 | 78.25 | 74.58 | 76.37 | 61.77 |

Joining the street view features after the second block gave the best F1 and IoU. The result depends on where the two are joined: some versions scored lower than the satellite image alone.

## Method

```mermaid
flowchart LR
    P[Street view photos<br>4 directions per point] --> V[VGG16-Places365<br>retrained on slum / non-slum]
    V --> F[128 numbers per photo] --> C[PCA<br>32 numbers] --> M[Interpolated to<br>32 feature maps]
    S[Satellite image<br>4 bands, 0.4 m] --> N[FCN-DK6<br>6 dilated blocks]
    M -- joined after block 1 to 5 --> N
    N --> O[Slum map]
```

| Part | Settings |
|---|---|
| Satellite image | GeoEye, 2018, pan-sharpened to 0.4 m, four bands |
| Tiles | 2000 x 2000 pixels (800 x 800 m), 10 for training and 2 for testing |
| Training | 125 x 125 pixel patches, batches of 64, SGD with learning rate 0.00001 and momentum 0.9, 30% for validation, early stopping after 10 epochs |
| Reference map | Jakarta's official 2017 slum map, adapted for the study |

The networks are in [`network.py`](slum_mapping/network.py), and the street view part is in [`street_view.py`](slum_mapping/street_view.py).

## Use it

```bash
git clone https://github.com/Abbas47/slum-mapping-street-view.git
cd slum-mapping-street-view
pip install .
```

**1. Street view.** Retrain VGG16, then turn each photo into 32 numbers. The Places365 weights are the file ending in `_notop.h5` from [Keras-VGG16-places365](https://github.com/GKalliatakis/Keras-VGG16-places365/releases).

```bash
python -m slum_mapping.street_view train PHOTOS --places places365_notop.h5 --out vgg16.keras
python -m slum_mapping.street_view features PHOTOS vgg16.keras --out features.csv
```

**2. Feature maps.** Interpolate the 32 columns to rasters on the same grid as the satellite tiles. The study did this in GIS software with inverse distance weighting, so it is not part of this code.

**3. Slum map.** Train with the features joined after block 2, then map and score the test tiles.

```bash
python -m slum_mapping.train DATA --fusion 2 --out fusion2.keras
python -m slum_mapping.predict DATA fusion2.keras --maps maps
```

`--fusion` also takes `none`, `stacked`, and 1 to 5. `DATA` needs three folders with GeoTIFFs of the same names (`area1.tif`, ...):

| Folder | Content |
|---|---|
| `raw_image` | satellite image, 4 bands |
| `raw_gfm` | street view feature maps, 32 bands |
| `ground_truth` | reference map: 1 = other, 2 = slum |

## What is and is not included

- The satellite images, street view photos and reference maps are not included. The satellite images were provided by ESA for this research, and the photos come from the Google Street View Static API.
- The trained models are not included, and the scores above are quoted from the paper. The automated tests check the code on small made-up images, not these scores.
- This is the study code rewritten for current versions of Keras, with the same networks and settings.

## Citation

```bibtex
@article{najmi2022slums,
  author  = {Najmi, Abbas and Gevaert, Caroline M. and Kohli, Divyani and Kuffer, Monika and Pratomo, Jati},
  title   = {Integrating Remote Sensing and Street View Imagery for Mapping Slums},
  journal = {ISPRS International Journal of Geo-Information},
  year    = {2022},
  volume  = {11},
  number  = {12},
  pages   = {631},
  doi     = {10.3390/ijgi11120631}
}
```

## Credit and license

The FCN-DK network is adapted from [field-boundary-delineation](https://github.com/resingm/field-boundary-delineation) (GPL-3.0), so this code is under the [GPL-3.0](LICENSE) too. The street view part uses the Places365 weights published with [Keras-VGG16-places365](https://github.com/GKalliatakis/Keras-VGG16-places365). The code was rewritten and tested with the help of AI coding tools.
