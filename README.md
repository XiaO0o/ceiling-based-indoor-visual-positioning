# Ceiling-based indoor visual positioning

[![Python 3.10 to 3.12](https://img.shields.io/badge/python-3.10%20to%203.12-4a6785)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-4a6785)](LICENSE)

Find out where you are in a building from one phone photo of the ceiling.

In a corridor, people and furniture block most views, but rarely the one of the ceiling. This project compares a
photo of the ceiling with reference photos taken along the corridors and returns the building, the corridor and the
distance along it. There are no beacons to install and no networks to train.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview-dark.svg">
    <img src="docs/figures/overview-light.svg" width="846" alt="Five steps with real photos. The query shows ceiling tiles and an air vent. The six most similar reference photos have similarities from 0.93 to 0.84. The best one is matched with the query. It has 83 inliers, its two neighbours about 30 and all others fewer than 10. DISK has a weight of 0.54, SuperPoint 0.23, ALIKED 0.22 and ORB 0.01.">
  </picture>
  <br>
  <em>From one photo to a place: find similar reference photos, match the details, and let four methods vote.</em>
</p>

[Installation](#installation) | [Quick start](#quick-start) | [How it works](#how-it-works) | [Results](#results) |
[Run the tests](#run-the-tests) | [Limitations](#limitations)

## Features

- Locates a single photo, five photos in a row or a whole walk.
- Four matching methods to choose from: [SuperPoint](https://arxiv.org/abs/1712.07629),
  [ALIKED](https://arxiv.org/abs/2304.03608) and [DISK](https://arxiv.org/abs/2006.13566) with
  [LightGlue](https://github.com/cvg/LightGlue), and ORB, which needs no network.
- Quality-aware hierarchical fusion (QAHF) combines the answers of all four. It has a mean error of 1.41 m, against
  2.04 m for the best single method.
- Takes 1.15 s per photo with all four methods on a laptop with an RTX 4070, or 0.08 s with ORB alone.
- Includes the scripts of all tests, so you can measure the error in your own building.

## Installation

You need Python 3.10 to 3.12.

```bash
git clone https://github.com/XiaO0o/ceiling-based-indoor-visual-positioning.git
cd ceiling-based-indoor-visual-positioning/ceiling_localization
pip install -r requirements.txt
```

To use a GPU, first install the `torch` and `torchvision` that fit your CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/). Everything also runs without a GPU, but slowly.

## Quick start

**1. Add your photos.** Walk along each corridor and take one photo of the ceiling per metre. Put the photos and
their distances into `data/raw`.

<details>
<summary>Folders and CSV files</summary>

```
data/raw/
├── EMBuilding/C1/               one folder per building and corridor
│   ├── Reference/               reference photos, EM_C1_ref_12.jpg
│   ├── Test/                    photos to locate, EM_C1_test_03.jpg
│   ├── SequenceFrames/PF_A/     photos of a walk, in order
│   └── Meta/sequence_meta.csv   sequence_id, sequence_type, start_m, end_m
└── global_meta/
    ├── all_reference_index.csv  building, corridor_id, image_name, distance_m
    ├── all_test_gt.csv          building, corridor_id, image_name, gt_distance_m, capture_device
    └── all_height_test_gt.csv   the same columns and height_level
```

`sequence_type` is `seq5` for five photos in a row and `particle_filter` for a walk. `capture_device` is
`ta_device` for photos from a second phone.

</details>

**2. Prepare the photos and compute their features.** Add `--device cuda` to the second script to use the GPU.

```bash
python preprocess_dataset.py --data_root data/raw --output_root data/preprocessed --normalize
for name in superpoint aliked disk orb; do
    python build_features.py --data_root data/preprocessed \
        --feature_root features/$name --extractor $name
done
```

**3. Locate a photo.** From Python, with all four methods:

```python
from pathlib import Path

from evaluation_utils import default_combinations
from quality_aware_hierarchical_fusion import QualityAwareHierarchicalFusion

localizer = QualityAwareHierarchicalFusion(
    data_root=Path("data/preprocessed"),
    feature_root=Path("features"),
    combos=default_combinations(),  # SuperPoint, ALIKED, DISK and ORB
    device="cpu",                   # or "cuda"
)

place = localizer.localize_path(Path("data/preprocessed/EMBuilding/C1/Test/EM_C1_test_03.jpg"))
print(place["pred_building"], place["pred_corridor"], place["dist_est_m"])
```

Or from the command line, with one method:

```bash
python localize.py --data_root data/preprocessed --feature_root features/superpoint \
    --query data/preprocessed/EMBuilding/C1/Test/EM_C1_test_03.jpg \
    --extractor superpoint --matcher lightglue --method weighted
```

## How it works

1. **Find similar photos.** The local features of a photo are averaged into one vector. The ten reference photos with
   the most similar vectors become the candidates.
2. **Match the details.** The features of the photo are matched with those of each candidate. A ceiling is flat, so
   correct matches fit one homography. RANSAC finds it and counts the matches that agree, the inliers.
3. **Vote for the place.** Every candidate votes for its corridor, and good matches count more. The known distances of
   the candidates in the winning corridor give the position.
4. **Fuse the methods.** Steps 1 to 3 run once per method. QAHF weighs the four answers by the quality of their
   matches, picks the corridor and combines the distances.

For five photos in a row, a weighted mean combines the results. For a walk, a Viterbi search finds the most plausible
path.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/matches-dark.svg">
    <img src="docs/figures/matches-light.svg" width="846" alt="Three queries, each beside the reference photo of the same place and beside a look-alike. In the right place 83 of 91, 47 of 80 and 71 of 171 matches are inliers. In the look-alikes 8 of 12, 4 of 4 and 13 of 31 are.">
  </picture>
  <br>
  <em>Why step 2 is needed: ceilings repeat, but a look-alike has far fewer matches that agree (green).</em>
</p>

The formulas and an example with nine photos are in [docs/how-it-works.md](docs/how-it-works.md).

## Results

The reference set has 209 photos from nine corridors in six buildings, mostly one per metre. The main test has 46
photos from six of them, taken with the same phone at the same height:

| Method | Right corridor | Mean error | Within 2 m | Time per photo |
| :-- | --: | --: | --: | --: |
| SuperPoint + LightGlue | 97.8% | 2.04 m | 82.6% | 0.39 s |
| ALIKED + LightGlue | 95.7% | 2.39 m | 76.1% | 0.32 s |
| DISK + LightGlue | 97.8% | 3.07 m | 65.2% | 0.40 s |
| ORB | 91.3% | 3.22 m | 67.4% | **0.08 s** |
| **QAHF, all four** | **100%** | **1.41 m** | **84.8%** | 1.15 s |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/results-dark.svg">
    <img src="docs/figures/results-light.svg" width="846" alt="Left: mean error of the five methods in the three tests. QAHF has the lowest error with the same phone and with a second phone, ORB at other heights. Middle: error against time, ORB is the fastest with 0.08 seconds and QAHF the slowest with 1.1 seconds. Right: mean error in each of six corridors. QAHF is best in corridors 1, 2, 3 and 5, and corridor 4 is hard for every method.">
  </picture>
  <br>
  <em>Mean error in all three tests, against the time per photo, and in each corridor of the main test.</em>
</p>

The fusion mainly removes large errors: its median error is about that of SuperPoint, 0.54 m against 0.51 m. When the
phone is held lower or higher than for the reference photos, the networks lose accuracy, and ORB alone is better than
QAHF.

<details>
<summary>Results with a second phone, at other heights and with several photos</summary>

| 51 photos, 5 of them from a second phone | Right corridor | Mean error | Within 2 m |
| :-- | --: | --: | --: |
| SuperPoint + LightGlue | 92.2% | 2.54 m | 80.4% |
| ALIKED + LightGlue | 94.1% | 2.46 m | 74.5% |
| DISK + LightGlue | 94.1% | 3.25 m | 62.7% |
| ORB | 86.3% | 3.38 m | 64.7% |
| **QAHF, all four** | **98.0%** | **1.60 m** | **82.4%** |

| 54 photos at a low, a middle and a high position | Right corridor | Mean error | Within 2 m |
| :-- | --: | --: | --: |
| SuperPoint + LightGlue | 85.2% | 6.46 m | 33.3% |
| ALIKED + LightGlue | 79.6% | 6.12 m | 35.2% |
| DISK + LightGlue | 81.5% | 5.05 m | 46.3% |
| **ORB** | **88.9%** | **3.30 m** | **72.2%** |
| QAHF, all four | 85.2% | 4.06 m | 61.1% |

| QAHF with several photos | Photos | Right corridor | Mean error |
| :-- | :-- | --: | --: |
| Five in a row, each alone | 35, in 7 sequences | **88.6%** | 2.50 m |
| Five in a row, combined | | 85.7% | **1.95 m** |
| Walk, each alone | 99, in 4 walks | 97.1% | 2.88 m |
| Walk, smoothed | | **97.9%** | **1.61 m** |

</details>

## Run the tests

Each test has a script for the single methods and one for QAHF, which ends in `_qahf`. For example:

```bash
python evaluate_standard_single_frame_qahf.py --data_root data/preprocessed \
    --feature_root features --output_root results/standard_single_frame_qahf
```

| Script | Test |
| :-- | :-- |
| `evaluate_standard_single_frame.py` | One photo at a time, in the corridors listed in `STANDARD_SCENES` |
| `evaluate_cross_device.py` | With photos from a second phone |
| `evaluate_height_variation.py` | Phone held lower and higher |
| `evaluate_short_sequence_fusion.py` | Five photos in a row |
| `evaluate_temporal_consistency.py` | Walks |

The results are CSV files. `generate_figures.py` turns them into charts and LaTeX tables, and its `--help` names the
folders it needs.

## Project structure

```
ceiling_localization/
├── preprocess_dataset.py                 converts the photos to grey and shrinks them
├── build_features.py                     computes the features of the reference photos
├── localize.py                           locates one photo from the command line
├── localization_engine.py                search, matching and vote of one method
├── quality_aware_hierarchical_fusion.py  QAHF
├── evaluate_*.py                         the tests
└── generate_figures.py                   charts and tables of the results
docs/
├── how-it-works.md                       formulas and an example
└── figures/                              pictures of this page, their data and draw.py
```

The photos of the tests are not in this repository.

## Limitations

- Hold the phone about as high as for the reference photos. At other heights the mean error of QAHF grows from 1.41 m
  to 4.06 m.
- Every corridor needs about one reference photo per metre, and two where the ceiling has little texture.
- Perforated panels give few reliable matches.
- The tests are small: 46 to 54 photos each, and only 5 from the second phone.
- The results were measured with another implementation of SuperPoint than the one installed now. On nine photos, both
  found the same best reference photo for seven, and differed on two with perforated panels.

## License

The code is under the [MIT license](LICENSE). SuperPoint is installed with LightGlue but has [its own
license](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE), which allows noncommercial
research only.

## Acknowledgements

This project uses [LightGlue](https://github.com/cvg/LightGlue) with its versions of SuperPoint, ALIKED and DISK,
[kornia](https://github.com/kornia/kornia) and [OpenCV](https://github.com/opencv/opencv).
