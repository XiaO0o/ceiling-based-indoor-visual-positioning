# How it works

These are the details behind the four steps in the [README](../README.md#how-it-works). Steps 1 and 2 are in
[localization_engine.py](../ceiling_localization/localization_engine.py), step 3 is in
[scene_aware_distance_estimator.py](../ceiling_localization/scene_aware_distance_estimator.py) and step 4 in
[quality_aware_hierarchical_fusion.py](../ceiling_localization/quality_aware_hierarchical_fusion.py).

## 1. Find similar photos

Photos are converted to grey, with a long side of at most 960 pixels. Every method extracts local descriptors $d_j$
from the query $I_q$ and the reference photos $I_i$. Their mean gives one vector per photo, and the ten reference
photos with the highest cosine similarity $s_i$ are kept:

```math
g(I) = \frac{\sum_j d_j}{\left\lVert \sum_j d_j \right\rVert}, \qquad s_i = g(I_q)^\top g(I_i)
```

## 2. Match the details

LightGlue matches the keypoints of SuperPoint, ALIKED and DISK. ORB uses the nearest neighbour with a ratio test.
RANSAC fits a homography and counts the $n_i$ inliers among the $m_i$ matches. Four matches always fit a homography,
so a handful of inliers means little.

## 3. Vote for the place

Each candidate votes for its corridor. The vote grows with its quality

```math
q_i = (n_i + 10^{-3}) \, (0.3 + c_i) \left(0.2 + \frac{n_i}{m_i}\right) (1 + s_i)
```

where $c_i$ is the mean confidence of its matches. The known distances of the candidates in the winning corridor give
the place. Candidates count more when their quality is high and when they lie close to the best one.

## 4. Fuse the methods

Method $k$ returns a corridor, a distance $\hat d_k$ and the values of its best candidate. They give its weight

```math
w_k = (n_k + 1)^{0.8} \, (0.25 + c_k) \, (0.6 + s_k)
```

The corridor with the largest sum of weights wins, and the methods that chose it give the distance:

```math
\hat d = \frac{\sum_k w_k^{1/\tau} \, \hat d_k}{\sum_k w_k^{1/\tau}}, \qquad \tau = 0.4
```

Outliers count less, and the best candidates of each method refine the result. It never lies more than 0.5 m outside
the photographed part of the corridor.

## Several photos

For five photos in a row, a weighted mean combines the results. For a walk, the six best candidates of each photo are
the states of a Viterbi search. A jump of $x$ metres costs up to $x^2 / 4.5$ and a change of corridor up to 8.

## An example with nine photos

Nine photos were compared with 55 reference photos of four ceilings: tiles (A), coffers (B), an open slot between
panels (C) and perforated panels (D). The queries come from an iPhone 16 Pro, the reference photos from an
iPhone 13 Pro.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/ranking-dark.svg">
    <img src="figures/ranking-light.svg" width="846" alt="Three matrices with one row for each of nine queries. The similarity is high for all photos of the right ceiling and lower for the others. The inliers are high for one to three neighbouring photos only, and close to zero for ceiling D. The networks have nearly all of the weight on ceilings A to C, and ORB gets 0.53, 0.23 and 0.25 on ceiling D.">
  </picture>
  <br>
  <em>Similarity and inliers of SuperPoint (SP), and the weight of each method in the fusion.</em>
</p>

- The similarity finds the right ceiling for all nine queries, but the photos of one ceiling hardly differ.
- The inliers find the place: only one to three neighbouring photos have many.
- On the perforated panels no method has more than 12 inliers, and part of the weight moves to ORB.
- The mean of the ORB descriptors hardly differs between photos. For four of the queries 1 to 6 the best reference
  photo is not among the ten candidates of ORB.
