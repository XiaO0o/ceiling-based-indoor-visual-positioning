# Ceiling-based indoor visual positioning

**Where in the building was this photo of the ceiling taken?**

In a corridor, people and furniture block most views, but rarely the one of the ceiling. This project matches a
phone photo of the ceiling with reference photos of known places. It returns the building, the corridor and the
distance along it, and needs no beacons and no training.

Four matching methods answer separately, and quality-aware hierarchical fusion (QAHF) weighs their answers. On 46
test photos QAHF always found the right corridor, with a mean error of 1.41 m. The best single method reached
2.04 m.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview-dark.svg">
  <img src="docs/figures/overview-light.svg" width="846" alt="Five steps with real photos. The query shows ceiling tiles and an air vent. The six most similar reference photos have similarities from 0.93 to 0.84. The best one is matched with the query. It has 83 inliers, its two neighbours about 30 and all others fewer than 10. DISK has a weight of 0.54, SuperPoint 0.23, ALIKED 0.22 and ORB 0.01.">
</picture>

**Figure 1. From a photo to a place.** (a) Query. (b) Six of the ten most similar reference photos, with their
similarity. (c) Matches with the best of them (red frame). (d) Inliers of all ten along the corridor, and the
estimated place (dashed). (e) Weight of each method in QAHF. Steps b to d show SuperPoint.

## Method

**Retrieval.** Photos are converted to grey, with a long side of at most 960 pixels. Every method extracts local
descriptors $d_j$ from the query $I_q$ and the reference photos $I_i$. Their mean gives one vector per photo, and
the ten reference photos with the highest cosine similarity $s_i$ are kept:

```math
g(I) = \frac{\sum_j d_j}{\left\lVert \sum_j d_j \right\rVert}, \qquad s_i = g(I_q)^\top g(I_i) \qquad\quad (1)
```

**Matching.** [LightGlue](https://arxiv.org/abs/2306.13643) matches the keypoints of
[SuperPoint](https://arxiv.org/abs/1712.07629), [ALIKED](https://arxiv.org/abs/2304.03608) and
[DISK](https://arxiv.org/abs/2006.13566). ORB uses the nearest neighbour with a ratio test. A ceiling is flat, so
correct matches fit one homography, and RANSAC counts the $n_i$ inliers among the $m_i$ matches (Figure 2).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/matches-dark.svg">
  <img src="docs/figures/matches-light.svg" width="846" alt="Three queries, each beside the reference photo of the same place and beside a look-alike. In the right place 83 of 91, 47 of 80 and 71 of 171 matches are inliers. In the look-alikes 8 of 12, 4 of 4 and 13 of 31 are.">
</picture>

**Figure 2. Matches in the right place and in a look-alike.** In each pair the query is on the left. The look-alike
is the most similar photo of another place with the same ceiling. The dots mark the matches of SuperPoint and
LightGlue, and lines join some of them. Four matches always fit a homography.

**Place.** Each candidate votes for its corridor. The vote grows with its quality

```math
q_i = (n_i + 10^{-3}) \, (0.3 + c_i) \left(0.2 + \frac{n_i}{m_i}\right) (1 + s_i) \qquad\quad (2)
```

where $c_i$ is the mean confidence of its matches. The known distances of the candidates in the winning corridor
give the place. Candidates count more when their quality is high and when they lie close to the best one.

**Fusion.** Method $k$ returns a corridor, a distance $\hat d_k$ and the values of its best candidate. They give its
weight

```math
w_k = (n_k + 1)^{0.8} \, (0.25 + c_k) \, (0.6 + s_k) \qquad\quad (3)
```

The corridor with the largest sum of weights wins, and the methods that chose it give the distance:

```math
\hat d = \frac{\sum_k w_k^{1/\tau} \, \hat d_k}{\sum_k w_k^{1/\tau}}, \qquad \tau = 0.4 \qquad\quad (4)
```

Outliers count less, and the best candidates of each method refine the result. It never lies more than 0.5 m
outside the photographed part of the corridor.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/ranking-dark.svg">
  <img src="docs/figures/ranking-light.svg" width="846" alt="Three matrices with one row for each of nine queries. The similarity is high for all photos of the right ceiling and lower for the others. The inliers are high for one to three neighbouring photos only, and close to zero for ceiling D. The networks have nearly all of the weight on ceilings A to C, and ORB gets 0.53, 0.23 and 0.25 on ceiling D.">
</picture>

**Figure 3. Nine queries against 55 reference photos.** The ceilings have tiles (A), coffers (B), an open slot
between panels (C) and perforated panels (D). (a) Cosine similarity and (b) inliers of SuperPoint (SP). (c) Weight of
each method in QAHF. The queries come from an iPhone 16 Pro, the reference photos from an iPhone 13 Pro.

Retrieval finds the right ceiling for all nine queries, but the photos of one ceiling hardly differ. Matching finds
the place. On the perforated panels no method has more than 12 inliers, and part of the weight moves to ORB.

**Several photos.** For five photos in a row, a weighted mean combines the results. For a walk, the six best
candidates of each photo are the states of a Viterbi search. A jump of $x$ metres costs up to $x^2 / 4.5$ and a
change of corridor up to 8.

## Results

**Data.** The 209 reference photos show nine corridors in six buildings, mostly one per metre. The first test has 46
photos from six corridors, taken with the same phone at the same height. The second adds 5 photos from another
phone. The third has 54 photos taken at a low, a middle and a high position.

**Table 1.** Results of the three tests. *Corridor* is the share of photos in the right corridor, *error* the mean
distance error, and *≤2 m* the share of photos with at most this error. SuperPoint, ALIKED and DISK use LightGlue.

<table>
  <tr>
    <th rowspan="2">Method</th>
    <th colspan="3">Same phone, 46 photos</th>
    <th colspan="3">Second phone, 51 photos</th>
    <th colspan="3">Other heights, 54 photos</th>
    <th rowspan="2">Time<br>(s)</th>
  </tr>
  <tr>
    <th>Corridor<br>(%)</th><th>Error<br>(m)</th><th>≤2 m<br>(%)</th>
    <th>Corridor<br>(%)</th><th>Error<br>(m)</th><th>≤2 m<br>(%)</th>
    <th>Corridor<br>(%)</th><th>Error<br>(m)</th><th>≤2 m<br>(%)</th>
  </tr>
  <tr><td>SuperPoint</td><td align="right">97.8</td><td align="right">2.04</td><td align="right">82.6</td><td align="right">92.2</td><td align="right">2.54</td><td align="right">80.4</td><td align="right">85.2</td><td align="right">6.46</td><td align="right">33.3</td><td align="right">0.39</td></tr>
  <tr><td>ALIKED</td><td align="right">95.7</td><td align="right">2.39</td><td align="right">76.1</td><td align="right">94.1</td><td align="right">2.46</td><td align="right">74.5</td><td align="right">79.6</td><td align="right">6.12</td><td align="right">35.2</td><td align="right">0.32</td></tr>
  <tr><td>DISK</td><td align="right">97.8</td><td align="right">3.07</td><td align="right">65.2</td><td align="right">94.1</td><td align="right">3.25</td><td align="right">62.7</td><td align="right">81.5</td><td align="right">5.05</td><td align="right">46.3</td><td align="right">0.40</td></tr>
  <tr><td>ORB</td><td align="right">91.3</td><td align="right">3.22</td><td align="right">67.4</td><td align="right">86.3</td><td align="right">3.38</td><td align="right">64.7</td><td align="right"><b>88.9</b></td><td align="right"><b>3.30</b></td><td align="right"><b>72.2</b></td><td align="right"><b>0.08</b></td></tr>
  <tr><td>QAHF</td><td align="right"><b>100.0</b></td><td align="right"><b>1.41</b></td><td align="right"><b>84.8</b></td><td align="right"><b>98.0</b></td><td align="right"><b>1.60</b></td><td align="right"><b>82.4</b></td><td align="right">85.2</td><td align="right">4.06</td><td align="right">61.1</td><td align="right">1.15</td></tr>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/results-dark.svg">
  <img src="docs/figures/results-light.svg" width="846" alt="Left: mean error of the five methods in the three tests. QAHF has the lowest error with the same phone and with a second phone, ORB at other heights. Middle: error against time, ORB is the fastest with 0.08 seconds and QAHF the slowest with 1.1 seconds. Right: mean error in each of six corridors. QAHF is best in corridors 1, 2, 3 and 5, and corridor 4 is hard for every method.">
</picture>

**Figure 4. Mean error.** (a) In the three tests. (b) Against the time for one photo on a laptop with an RTX 4070, same
phone. (c) In each corridor, same phone, with the lowest value in bold.

QAHF has the lowest error with both phones. Its median error is about that of SuperPoint, 0.54 m against 0.51 m, so
it mainly removes large errors. At other heights the networks lose the most, and ORB alone is better than QAHF.

**Table 2.** QAHF with several photos.

| | Photos | Corridor | Error |
| :-- | :-- | --: | --: |
| Five in a row, each alone | 35, in 7 sequences | **88.6%** | 2.50 m |
| Five in a row, combined | | 85.7% | **1.95 m** |
| Walk, each alone | 99, in 4 walks | 97.1% | 2.88 m |
| Walk, smoothed | | **97.9%** | **1.61 m** |

## Usage

Python 3.10 to 3.12. The networks also run without a GPU, but slowly. To choose a CUDA version, first install `torch`
and `torchvision` together from [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/XiaO0o/ceiling-based-indoor-visual-positioning.git
cd ceiling-based-indoor-visual-positioning/ceiling_localization
pip install -r requirements.txt
```

The full set of photos is not in this repository. Put your own in this layout:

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
`ta_device` for the second phone.

Prepare the photos and compute the features of the reference photos with each method. `--device cuda` uses the GPU,
here and below.

```bash
python preprocess_dataset.py --data_root data/raw --output_root data/preprocessed --normalize
for name in superpoint aliked disk orb; do
    python build_features.py --data_root data/preprocessed \
        --feature_root features/$name --extractor $name
done
```

Locate one prepared photo with one method:

```bash
python localize.py --data_root data/preprocessed --feature_root features/superpoint \
    --query data/preprocessed/EMBuilding/C1/Test/EM_C1_test_03.jpg \
    --extractor superpoint --matcher lightglue --method weighted
```

Run a test with QAHF. The results are written to CSV files:

```bash
python evaluate_standard_single_frame_qahf.py --data_root data/preprocessed \
    --feature_root features --output_root results/standard_single_frame_qahf
```

| Script | Test |
| :-- | :-- |
| `evaluate_standard_single_frame.py` | Same phone, in the corridors listed in `STANDARD_SCENES` |
| `evaluate_cross_device.py` | Second phone |
| `evaluate_height_variation.py` | Other heights |
| `evaluate_short_sequence_fusion.py` | Five photos in a row |
| `evaluate_temporal_consistency.py` | Walks |

These scripts run each method alone. The ones that end in `_qahf` run QAHF, with the same options.
`generate_figures.py` turns their results into charts and LaTeX tables, and its `--help` names the folders it needs.

[localization_engine.py](ceiling_localization/localization_engine.py) holds the search, the matching and the vote of
one method, and [quality_aware_hierarchical_fusion.py](ceiling_localization/quality_aware_hierarchical_fusion.py)
holds QAHF. [draw.py](docs/figures/draw.py) draws the figures on this page from the
[data](docs/figures/data) next to it.

## Limitations

- **Height.** The phone should be held as high as for the reference photos. At other heights the mean error of QAHF
  grows from 1.41 m to 4.06 m.
- **Reference photos.** Every corridor needs about one photo per metre, and two where the ceiling has little texture.
- **Fine patterns.** Perforated panels give few reliable matches (ceiling D in Figure 3).
- **Retrieval with ORB.** The mean of its descriptors hardly differs between photos. For four of the queries 1 to 6
  the best reference photo is not among its ten candidates.
- **Small tests.** The tests in Table 1 have 46 to 54 photos, and only 5 come from the second phone.
- **SuperPoint.** The results were measured with another implementation of SuperPoint than the one used now. For seven
  of the nine queries in Figure 3 both find the same best reference photo. The other two show ceiling D.

## License

[MIT](LICENSE). SuperPoint is installed with LightGlue, but has [its own
license](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE), which allows noncommercial
research only.
