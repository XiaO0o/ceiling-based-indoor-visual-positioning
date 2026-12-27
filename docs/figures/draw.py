"""Draw the figures of the README and of docs/how-it-works.md from data/ and photos/.

    python3 docs/figures/draw.py        writes docs/figures/*.svg, needs matplotlib
"""

import base64
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "ceiling_localization"))
from quality_aware_hierarchical_fusion import _prediction_weight  # noqa: E402
from scene_aware_distance_estimator import estimate_distance  # noqa: E402

INCH = 100  # pixels; GitHub shows the figures 846 pixels wide

STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.linewidth": .8, "lines.linewidth": 1.3, "patch.linewidth": .8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": .8, "ytick.major.width": .8, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "axes.grid": True, "grid.linewidth": .5, "axes.axisbelow": True,
    "legend.fancybox": False, "legend.framealpha": 1, "legend.borderpad": .35, "legend.handlelength": 1.2,
    "svg.fonttype": "path", "svg.hashsalt": "ceiling-readme", "figure.dpi": INCH, "savefig.transparent": True,
}
THEMES = {
    "light": dict(ink="#000000", soft="#8a8a8a", grid="#d9d9d9", fill="#ececec", paper="#ffffff", blue="#33608c", red="#a8383b"),
    "dark": dict(ink="#e6edf3", soft="#8b949e", grid="#2f353d", fill="#262c34", paper="#0d1117", blue="#86b0dc", red="#e08a8a"),
}
# On the photos, which look the same in both themes
INLIER, OUTLIER = "#2f9e63", "#c8474c"

METHODS = ("SuperPoint + LightGlue", "ALIKED + LightGlue", "DISK + LightGlue", "ORB", "QAHF")
SHORT = {"superpoint": "SuperPoint", "aliked": "ALIKED", "disk": "DISK", "orb": "ORB"}


def read(name):
    with open(OUT / "data" / name, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def use(theme):
    c = THEMES[theme]
    plt.rcParams.update(STYLE)
    plt.rcParams.update({
        "text.color": c["ink"], "axes.labelcolor": c["ink"], "axes.edgecolor": c["ink"], "xtick.color": c["ink"],
        "ytick.color": c["ink"], "grid.color": c["grid"], "legend.edgecolor": c["soft"], "legend.facecolor": c["paper"],
        "axes.facecolor": "none",
    })
    return c


def place(fig, x, y, w, h, **more):
    """Axes at a place given in pixels from the top left corner."""
    width, height = fig.get_size_inches() * INCH
    return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height], **more)


def canvas(fig):
    """Axes over the whole figure, with pixels from the top left corner as coordinates."""
    width, height = fig.get_size_inches() * INCH
    ax = place(fig, 0, 0, width, height)
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return ax


def below(fig, x, text):
    """The label of one part of the figure, centred on x."""
    width, height = fig.get_size_inches() * INCH
    fig.text(x / width, 8 / height, text, ha="center", va="baseline", fontsize=10.5)


def photo(ax, name, x, y, w, edge=None, width=.8):
    """A photo with its top left corner at x, y. save() puts the JPEG file itself in the place of this rectangle."""
    h = w * .75
    ax.add_patch(Rectangle((x, y), w, h, fc="#808080", ec="none", gid=f"photo-{name}", zorder=2))
    if edge:
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=edge, lw=width, zorder=5))
    return h


def save(fig, name, theme):
    path = OUT / f"{name}-{theme}.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)

    def embed(match):
        x, y = zip(*((float(a), float(b)) for a, b in re.findall(r"[ML] (\S+) (\S+)", match[2])))
        data = base64.b64encode((OUT / "photos" / f"{match[1]}.jpg").read_bytes()).decode()
        return (f'<image x="{min(x):.2f}" y="{min(y):.2f}" width="{max(x) - min(x):.2f}" height="{max(y) - min(y):.2f}"'
                f' preserveAspectRatio="none" xlink:href="data:image/jpeg;base64,{data}"/>')

    text = path.read_text(encoding="utf-8")
    text = re.sub(r'<g id="photo-([\w-]+)">\s*<path d="([^"]+)"[^>]*/>\s*</g>', embed, text)
    assert 'id="photo-' not in text
    path.write_text("".join(line.rstrip() + "\n" for line in text.splitlines()), encoding="utf-8", newline="\n")


def spread(rows, gap, most):
    """Matches whose lines stay at least gap pixels apart in the middle between the two photos."""
    kept = []
    for row in sorted(rows, key=lambda r: -r["span"]):
        if len(kept) < most and all(abs(row["middle"] - other["middle"]) >= gap for other in kept):
            kept.append(row)
    return kept


def pair(ax, query, reference, x, y, w, between, gap, most, dot=1.5, line=.9, label=(0, 0)):
    """Two photos side by side. Every match is a dot, and some that lie apart are joined by a line."""
    h = photo(ax, f"query-{query}", x, y, w)
    photo(ax, f"reference-{reference}", x + w + between, y, w)
    rows = []
    for r in read("matches.csv"):
        if (r["query"], r["reference"]) == (query, reference):
            p = (x + float(r["x_query"]) / 960 * w, y + float(r["y_query"]) / 720 * h)
            q = (x + w + between + float(r["x_reference"]) / 960 * w, y + float(r["y_reference"]) / 720 * h)
            rows.append(dict(p=p, q=q, inlier=r["inlier"] == "1", middle=(p[1] + q[1]) / 2, span=q[0] - p[0]))
    inliers = [r for r in rows if r["inlier"]]
    share = len(inliers) / len(rows)
    clear = [r for r in rows if r["p"][0] > x + label[0] or r["p"][1] > y + label[1]]  # no line starts under the label
    chosen = spread([r for r in clear if r["inlier"]], gap, max(1, round(most * share)))
    chosen += spread([r for r in clear if not r["inlier"]], gap, round(most * (1 - share)))
    for r in sorted(rows, key=lambda r: r["inlier"]):
        color = INLIER if r["inlier"] else OUTLIER
        ax.plot(*zip(r["p"], r["q"]), "o", ms=dot, mew=0, color=color, zorder=3)
    for r in sorted(chosen, key=lambda r: r["inlier"]):
        color = INLIER if r["inlier"] else OUTLIER
        ax.plot(*zip(r["p"], r["q"]), "-o", lw=line, ms=dot + 1, mew=0, color=color, zorder=4, solid_capstyle="round")
    return h, len(inliers), len(rows)


# --- Matches in the right place and in a look-alike ---

def matches(theme):
    use(theme)
    fig = plt.figure(figsize=(8.46, 5.36))
    ax = canvas(fig)
    w, between, h = 202, 6, 151.5
    left, right = 0, 846 - 2 * w - between
    for x, text in ((left, "right place"), (right, "look-alike")):
        ax.text(x + w + between / 2, 11, text, ha="center", va="center", fontsize=11)
    for i, (query, place_, other) in enumerate((("5450", "2574", "2565"), ("5455", "2587", "2597"), ("5463", "2617", "2611"))):
        y = 24 + i * (h + 9)
        for x, reference in ((left, place_), (right, other)):
            _, inliers, total = pair(ax, query, reference, x, y, w, between, 6.5, 16, label=(84, 24))
            ax.text(x + 6, y + 13, f"inliers: {inliers}/{total}", color="white", va="center", fontsize=9.5, zorder=6,
                    bbox=dict(boxstyle="square,pad=.22", fc="#000000", ec="none", alpha=.62))
    y = 24 + 3 * (h + 9) + 11
    handles = [Line2D([], [], color=INLIER, marker="o", ms=3, lw=1.1), Line2D([], [], color=OUTLIER, marker="o", ms=3, lw=1.1)]
    ax.legend(handles, ("agrees with the homography", "does not agree"), ncol=2, frameon=False, loc="center",
              bbox_to_anchor=(423, y), bbox_transform=ax.transData, handlelength=1.8, columnspacing=2.4, borderpad=0)
    save(fig, "matches", theme)


# --- Every query with every reference photo ---

CEILINGS = (("A", 2562, 2581), ("B", 2582, 2597), ("C", 2608, 2617), ("D", 2618, 2627))


def ceiling(reference):
    return next(name for name, first, last in CEILINGS if first <= int(reference) <= last)


def ranking(theme):
    c = use(theme)
    everything = read("pairs.csv")
    rows = [r for r in everything if r["method"] == "superpoint"]
    queries, references = sorted({r["query"] for r in rows}), sorted({r["reference"] for r in rows})
    table = {(r["query"], r["reference"]): r for r in rows}
    kind = [ceiling(r) for r in references]
    edges = [kind.index(name) for name in "BCD"]
    first = (2, 5, 6)  # the first query of ceilings B, C and D
    colors = LinearSegmentedColormap.from_list("blues", [c["paper"], c["blue"], "#0f2740" if theme == "light" else "#eaf3fd"])
    fig = plt.figure(figsize=(8.46, 2.3))
    top, h = 24, 142

    def matrix(x, w, values, low, high, **more):
        a = place(fig, x, top, w, h)
        mesh = a.pcolormesh(np.clip(values, low, high), cmap=colors, vmin=low, vmax=high, **more)
        a.invert_yaxis()
        a.grid(False)
        a.tick_params(length=0)
        for g in first:
            a.axhline(g, color=c["ink"], lw=.6)
        a.set_yticks([i + .5 for i in range(len(queries))], [str(i + 1) for i in range(len(queries))])
        return a, mesh

    for x, key, low, high, ticks, label, name in ((32, "similarity", .5, 1, (.5, .75, 1), "cosine similarity", "(a) Retrieval"),
                                                  (352, "inliers", 0, 80, (0, 20, 40, 60, 80), "inliers", "(b) Matching")):
        values = np.array([[float(table[q, r][key]) for r in references] for q in queries])
        a, mesh = matrix(x, 238, values, low, high, edgecolors="face", lw=.3)
        for e in edges:
            a.axvline(e, color=c["ink"], lw=.6)
        a.set_xticks([(p + q) / 2 for p, q in zip([0, *edges], [*edges, len(references)])], [n for n, _, _ in CEILINGS])
        a.set_xlabel("reference photos of ceilings A to D", labelpad=2)
        if key == "similarity":
            a.set_ylabel("query", labelpad=3)
        bar = fig.colorbar(mesh, cax=place(fig, x + 245, top, 8, h))
        bar.outline.set_linewidth(.8)
        bar.ax.tick_params(length=2.5, right=True, left=False, labelsize=9)
        bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        fig.text((x + 253) / 846, 1 - 13 / 230, label, ha="right", va="center", fontsize=9.5)
        below(fig, x + 119, name)

    share = np.array([[weights(everything, q)[m] for m in SHORT] for q in queries])
    a, _ = matrix(676, 166, share, 0, .8, edgecolors=c["paper"], lw=.8)
    for i, j in np.ndindex(share.shape):
        a.text(j + .5, i + .53, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
               color=c["paper"] if share[i, j] > .33 else c["ink"])
    a.set_xticks([i + .5 for i in range(4)], ["SP", "ALIKED", "DISK", "ORB"], fontsize=8.5)
    a.set_xlabel("method", labelpad=2)
    fig.text(842 / 846, 1 - 13 / 230, "weight", ha="right", va="center", fontsize=9.5)
    below(fig, 676 + 83, "(c) Fusion")
    save(fig, "ranking", theme)


# --- From a photo to a place ---

def locate(rows, query, method):
    """The ten most similar reference photos, and the place that the project finds with them.

    The numbers of the photos stand for the distance along the corridor, because they were taken in order.
    """
    mine = sorted((r for r in rows if r["query"] == query and r["method"] == method), key=lambda r: -float(r["similarity"]))
    kept = [dict(building="", corridor=ceiling(r["reference"]), ref_filename=r["reference"], dist_m=float(r["reference"]),
                 similarity=float(r["similarity"]), matches=int(r["matches"]), inliers=int(r["inliers"]),
                 avg_conf=float(r["confidence"])) for r in mine[:10]]
    return kept, estimate_distance(kept, method="weighted", topm=10)


def weights(rows, query):
    """The share of every method in the vote for one query."""
    found = {}
    for method in SHORT:
        kept, place_ = locate(rows, query, method)
        best = next(k for k in kept if k["ref_filename"] == place_["best_ref_filename"])
        found[method] = _prediction_weight(dict(best_inliers=best["inliers"], best_avg_conf=best["avg_conf"],
                                                best_similarity=best["similarity"]))
    return {method: value / sum(found.values()) for method, value in found.items()}


def overview(theme):
    c = use(theme)
    rows = read("pairs.csv")
    kept, place_ = locate(rows, "5450", "superpoint")
    fig = plt.figure(figsize=(8.46, 1.42))
    ax = canvas(fig)
    top, w, h = 12, 100, 75

    def arrow(x):
        ax.annotate("", xy=(x + 18, top + h / 2), xytext=(x, top + h / 2), arrowprops=dict(
            arrowstyle="-|>,head_width=.2,head_length=.4", color=c["ink"], lw=.9, shrinkA=0, shrinkB=0))

    # (a) the query
    photo(ax, "query-5450", 0, top, w, c["ink"])
    below(fig, w / 2, "(a) Query")
    arrow(w + 6)

    # (b) the most similar reference photos
    x, small = w + 30, 43
    for i, r in enumerate(kept[:6]):
        u, v = x + i % 3 * (small + 5), top - 7 + i // 3 * 46
        photo(ax, f"reference-{r['ref_filename']}", u, v, small, c["red"] if i == 0 else None, 1.4)
        ax.text(u + small / 2, v + small * .75 + 6.5, f"{r['similarity']:.2f}", ha="center", va="center", fontsize=8.5)
    below(fig, x + 69.5, "(b) Retrieval")
    arrow(x + 139 + 6)

    # (c) matched corners in the best one
    x += 139 + 30
    pair(ax, "5450", "2574", x, top, w, 4, 6.5, 9, 1.2, .8)
    below(fig, x + w + 2, "(c) Matching, RANSAC")
    arrow(x + 2 * w + 4 + 6)

    # (d) inliers of the ten candidates along the corridor
    x += 2 * w + 4 + 64
    a = place(fig, x, top - 5, 96, h - 5)
    a.bar([r["dist_m"] - 2561 for r in kept], [r["inliers"] for r in kept], width=.8, color=c["blue"], lw=0)
    a.axvline(place_["dist_est_m"] - 2561, color=c["red"], lw=1, ls=(0, (4, 2.5)), zorder=4)
    a.set(xlim=(0, 21), ylim=(0, 95), xticks=(5, 10, 15, 20), yticks=(0, 40, 80))
    a.tick_params(labelsize=8.5, pad=2)
    a.set_xlabel("photo along the corridor", fontsize=9, labelpad=1)
    a.set_ylabel("inliers", fontsize=9, labelpad=1)
    below(fig, x + 48, "(d) Place")
    arrow(x + 96 + 6)

    # (e) how much each method counts
    share = weights(rows, "5450")
    x += 96 + 90
    a = place(fig, x, top - 5, 842 - x, h - 5)
    a.barh(range(4), [share[m] for m in SHORT], height=.62, color=[c["blue"]] * 4, lw=0)
    a.set(xlim=(0, .6), ylim=(3.6, -.6), xticks=(0, .3, .6), xticklabels=("0", ".3", ".6"))
    a.set_yticks(range(4), [SHORT[m] for m in SHORT])
    a.grid(axis="y", visible=False)
    a.tick_params(labelsize=8.5, pad=2)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("weight", fontsize=9, labelpad=1)
    below(fig, x + 20, "(e) QAHF")
    save(fig, "overview", theme)


# --- Results ---

def results(theme):
    c = use(theme)
    grey = {"light": ("#4a4a4a", "#8c8c8c", "#c6c6c6", c["paper"]), "dark": ("#d0d7de", "#8b949e", "#4a525c", c["paper"])}[theme]
    colors = dict(zip(METHODS, (*grey, c["blue"])))
    rows = {(r["test"], r["method"]): r for r in read("results.csv")}
    fig = plt.figure(figsize=(8.46, 2.62))

    # (a) mean error in the three tests
    a = place(fig, 40, 40, 254, 156)
    for i, test in enumerate(("standard", "device", "height")):
        for j, method in enumerate(METHODS):
            value = float(rows[test, method]["mean_error_m"])
            a.bar(i + (j - 2) * .16, value, width=.16, color=colors[method], ec=c["ink"], lw=.6,
                  hatch="////" if method == "ORB" else None, label=method if i == 0 else None, zorder=3)
    a.set(xlim=(-.55, 2.55), ylim=(0, 7), ylabel="mean error (m)")
    a.set_xticks(range(3), ("same phone", "second phone", "other heights"))
    a.tick_params(axis="x", length=0)
    a.grid(axis="x", visible=False)
    fig.legend(*a.get_legend_handles_labels(), ncol=5, loc="center", bbox_to_anchor=(.5, 1 - 15 / 262), frameon=False,
               columnspacing=1.8, handlelength=1.3, handletextpad=.5)
    below(fig, 40 + 127, "(a) Error in the three tests")

    # (b) error against time
    a = place(fig, 350, 40, 184, 156)
    for method, mark, dx, dy, ha in zip(METHODS, "osD^*", (-9, -9, 0, 9, -9), (-1, -2, 11, 1, 1), ("right", "right", "center", "left", "right")):
        r = rows["standard", method]
        x, y = float(r["ms_per_photo"]) / 1000, float(r["mean_error_m"])
        a.plot(x, y, mark, ms=10 if mark == "*" else 6, color=c["blue"] if method == "QAHF" else c["ink"], mew=0, zorder=4)
        a.annotate(method.split(" +")[0], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=9.5)
    a.set(xscale="log", xlim=(.04, 2.4), ylim=(1, 3.6), xlabel="time per photo (s)", ylabel="mean error (m)", yticks=(1, 1.5, 2, 2.5, 3, 3.5))
    a.set_xticks((.05, .1, .2, .5, 1, 2), ("0.05", "0.1", "0.2", "0.5", "1", "2"))
    a.minorticks_off()
    below(fig, 350 + 92, "(b) Error and time")

    # (c) mean error by corridor
    a = place(fig, 650, 40, 192, 156)
    table = {r["method"]: [float(r[f"corridor_{i}"]) for i in range(1, 7)] for r in read("corridors.csv")}
    values = np.array([table[m] for m in METHODS])
    shade = LinearSegmentedColormap.from_list("blues", [c["paper"], c["blue"]])
    a.pcolormesh(values, cmap=shade, vmin=0, vmax=8, edgecolors=c["paper"], lw=.8)
    for i, j in np.ndindex(values.shape):
        a.text(j + .5, i + .5, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color=c["paper"] if values[i, j] > 5.5 else c["ink"],
               fontweight="bold" if values[i, j] == values[:, j].min() else "normal")
    a.invert_yaxis()
    a.grid(False)
    a.tick_params(length=0)
    a.set_xticks([i + .5 for i in range(6)], [str(i) for i in range(1, 7)])
    a.set_yticks([i + .5 for i in range(5)], [m.split(" +")[0] for m in METHODS])
    a.set_xlabel("corridor")
    below(fig, 650 + 96, "(c) Mean error (m) by corridor")
    save(fig, "results", theme)


if __name__ == "__main__":
    for theme in THEMES:
        for figure in (overview, matches, ranking, results):
            figure(theme)
    for path in sorted(OUT.glob("*.svg")):
        print(path.name, path.stat().st_size // 1024, "KB")
