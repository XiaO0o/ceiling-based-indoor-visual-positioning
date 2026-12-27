"""Match every query with every reference photo and write data/pairs.csv and data/matches.csv.

    python3 docs/figures/match_photos.py PHOTOS

PHOTOS holds query-*.jpg and reference-*.jpg. The methods are those of ceiling_localization/, so its
requirements are needed. The full set of 64 photos is not in this repository, only those in photos/.
"""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ceiling_localization"))

import cv2

from feature_extractor import create_extractor
from matcher import create_matcher
from preprocess_dataset import preprocess_image

METHODS = {"superpoint": "lightglue", "aliked": "lightglue", "disk": "lightglue", "orb": "classic"}
# The pairs in the figure with the matches: the right place and the most similar photo of another one
SHOWN = {("5450", "2574"), ("5450", "2565"), ("5455", "2587"), ("5455", "2597"), ("5463", "2617"), ("5463", "2611")}


def features(extractor, path):
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    found = extractor.extract(preprocess_image(grey, max_long_edge=960, normalize=True))
    return found, extractor.compute_global_desc(found["descriptors"])


def match(folder, method):
    """The rows of both files for one method."""
    extractor = create_extractor(method)
    matcher = create_matcher(METHODS[method], extractor=method)
    photos = {path.stem: features(extractor, path) for path in sorted(folder.glob("*.jpg"))}
    pairs, matches = [], []
    for name0, (f0, vector0) in photos.items():
        for name1, (f1, vector1) in photos.items():
            if not (name0.startswith("query-") and name1.startswith("reference-")):
                continue
            result = matcher.match(f0["keypoints"], f0["descriptors"], f1["keypoints"], f1["descriptors"],
                                   scores0=f0["scores"], scores1=f1["scores"],
                                   image_size0=f0["image_size"], image_size1=f1["image_size"])
            query, reference = name0.split("-")[1], name1.split("-")[1]
            pairs.append((method, query, reference, result["matches"], result["inliers"],
                          f"{result['avg_conf']:.4f}", f"{float(vector0 @ vector1):.5f}"))
            if method == "superpoint" and (query, reference) in SHOWN:
                for (x0, y0), (x1, y1), inlier in zip(result["points0"], result["points1"], result["mask"]):
                    matches.append((query, reference, f"{x0:.1f}", f"{y0:.1f}", f"{x1:.1f}", f"{y1:.1f}", int(inlier)))
    return pairs, matches


def write(name, head, rows):
    with open(HERE / "data" / name, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(head)
        writer.writerows(rows)


if __name__ == "__main__":
    pairs, matches = [], []
    for method in METHODS:
        more = match(Path(sys.argv[1]), method)
        pairs += more[0]
        matches += more[1]
    write("pairs.csv", ("method", "query", "reference", "matches", "inliers", "confidence", "similarity"), pairs)
    write("matches.csv", ("query", "reference", "x_query", "y_query", "x_reference", "y_reference", "inlier"), matches)
