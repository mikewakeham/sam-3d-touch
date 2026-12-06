"""Figures for analyze.py results: one summary page and per-sample views."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

from analyze import CALIBRATION_MARGINS, NEIGHBORS, REGIONS, VOXEL, load_records, load_sample  # noqa: E402

NAMES = {"decoded_gt": "target", "grasp_pointmap_camframe": "base",
         "grasp_pointmap_contact_joint_camframe": "contact joint", "grasp_pointmap_surface_camframe": "surface (oracle)"}
REGION_COLORS = {"contact": "#222222", "hand_only": "#d1495b", "far": "#bbbbbb"}


class Short(dict):
    def __missing__(self, condition):  # e.g. grasp_pointmap_contact_hand_s1_joint_camframe -> contact_hand_s1_joint
        return condition.removeprefix("grasp_pointmap_").removesuffix("_camframe")


SHORT = Short(NAMES)


def model_conditions(summary):
    """Evaluated runs in the summary: base and contact joint first, the surface oracle last."""
    runs = [c for c in summary["settings"]["conditions"] if c != "decoded_gt"]
    order = {"grasp_pointmap_camframe": 0, "grasp_pointmap_contact_joint_camframe": 1, "grasp_pointmap_surface_camframe": 3}
    return sorted(runs, key=lambda c: order.get(c, 2))


def read(results):
    rows = list(csv.DictReader(open(results / "per_sample.csv")))
    for row in rows:
        for key, value in row.items():
            if key not in ("sample_id", "condition"):
                row[key] = float(value)
    return rows, json.loads((results / "summary.json").read_text())


def by_condition(rows, condition, key):
    return np.array([r[key] for r in rows if r["condition"] == condition])


def summary_figure(rows, summary, results):
    settings = summary["settings"]
    conditions = model_conditions(summary)
    fig, axes = plt.subplots(2, 4, figsize=(24, 10.5))

    ax = axes[0, 0]
    target = [r for r in rows if r["condition"] == "decoded_gt"]
    for condition, style in [("decoded_gt", "k-"), *[(c, "--") for c in conditions]]:
        values = [np.mean([r[f"{'target_' if condition == 'decoded_gt' else ''}inside_hand_voxels_margin{m:g}"]
                           / max(r["target_voxels" if condition == "decoded_gt" else "predicted_voxels"], 1)
                           for r in rows if r["condition"] == (condition if condition != "decoded_gt" else "decoded_gt")])
                  for m in CALIBRATION_MARGINS]
        ax.plot(CALIBRATION_MARGINS, 100 * np.array(values), style, marker="o", label=SHORT[condition])
    ax.axvline(settings["inside_margin_percent"] / (100 * VOXEL), color="0.6", lw=0.8)
    ax.set_xlabel("depth inside the hand counted (voxels; 1 voxel = 1.56% of object size)")
    ax.set_ylabel("% of surface voxels inside the hand (mean over samples)")
    ax.set_title("Calibration: surface voxels inside the hand vs depth margin\n(target = how much true surface the rendered hand overlaps)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    data = [100 * by_condition(rows, "decoded_gt", "inside_hand_share")] + \
           [100 * by_condition(rows, c, "inside_hand_share") for c in conditions]
    labels = ["target"] + [SHORT[c] for c in conditions]
    ax.boxplot(data, showfliers=False)
    top = max(np.max(v) for v in data) * 1.08
    for i, values in enumerate(data, 1):
        ax.scatter(np.full(len(values), i) + np.random.default_rng(i).uniform(-.15, .15, len(values)), values, s=6, alpha=.5)
        ax.text(i, top, f"mean {np.mean(values):.2f}%\n{100 * np.mean(values > 0):.0f}% of samples > 0",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(top=top * 1.15)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    ax.set_ylabel("% of predicted surface voxels inside the hand")
    ax.set_title(f"Predicted surface inside the hand (deeper than {settings['inside_margin_percent']:.2f}% of object size)")

    ax = axes[0, 2]
    width, x = 0.38, np.arange(len(conditions))
    for offset, kind in ((-width / 2, "missing"), (width / 2, "extra")):
        bottom = np.zeros(len(conditions))
        for name in REGIONS:
            share = np.array([100 * summary[c][f"{kind}_share_{name}"] for c in conditions])
            ax.bar(x + offset, share, width, bottom=bottom, color=REGION_COLORS[name],
                   edgecolor="white", label=name.replace("_", "-") if kind == "missing" else None,
                   hatch=None if kind == "missing" else "//")
            bottom += share
    ax.set_xticks(x, [SHORT[c] + "\nmissing | extra" for c in conditions], fontsize=8)
    ax.set_ylabel("% of all wrong voxels")
    ax.set_title(f"Where the wrong voxels are (region radius {settings['radius_percent']:.1f}% of object size)\n"
                 f"target surface: {100 * summary['target']['share_contact']:.1f}% near contacts, "
                 f"{100 * summary['target']['share_hand_only']:.1f}% near hand only, {100 * summary['target']['share_far']:.1f}% far")
    ax.legend(title="region", fontsize=8)

    ax = axes[1, 0]
    width = 0.13
    for k, name in enumerate(REGIONS):
        for j, kind in enumerate(("missing", "extra")):
            offset = (2 * k + j - 2.5) * width
            values = [100 * summary[c][f"{kind}_rate_{name}"] for c in conditions]
            bars = ax.bar(x + offset, values, width, color=REGION_COLORS[name], hatch=None if kind == "missing" else "//",
                          edgecolor="white", label=f"{name.replace('_', '-')} {kind}")
            ax.bar_label(bars, fmt="%.0f", fontsize=6)
    ax.set_xticks(x, [SHORT[c] for c in conditions], fontsize=8)
    ax.set_ylabel("% wrong within the region")
    ax.set_title("Error rate inside each region\nmissing: % of true voxels there not predicted; "
                 "extra: % of predicted voxels there not true", fontsize=10)
    ax.legend(fontsize=7, ncol=3)

    ax = axes[1, 1]
    bounds = [("fscore", "as predicted", "#bbbbbb"), ("carved_fscore", "voxels inside the hand removed", "#7a9cc6"),
              ("oracle_hand_only_fscore", "all errors near the hand (not contacts) fixed", "#d1495b"),
              ("oracle_contact_fscore", "all errors near contacts fixed", "#222222"),
              ("oracle_far_fscore", "all errors far from both fixed", "#999999")]
    width = 0.16
    before = [100 * summary[c]["fscore"] for c in conditions]
    for k, (key, label, color) in enumerate(bounds):
        values = [100 * summary[c][key] for c in conditions]
        bars = ax.bar(x + (k - 2) * width, values, width, color=color, label=label)
        if k:
            ax.bar_label(bars, labels=[f"+{v - b:.2f}" for v, b in zip(values, before)], fontsize=7)
    after = [100 * max(summary[c][key] for key, _, _ in bounds) for c in conditions]
    if "grasp_pointmap_camframe" in summary and "grasp_pointmap_contact_joint_camframe" in summary:
        gap = 100 * (summary["grasp_pointmap_contact_joint_camframe"]["fscore"] - summary["grasp_pointmap_camframe"]["fscore"])
        ax.text(0.02, 0.97, f"base -> contact joint gap: {gap:+.2f} F-score points", transform=ax.transAxes, va="top")
    ax.set_ylim(min(before) - 5, max(after) + 3)
    ax.set_xticks(x, [SHORT[c] for c in conditions], fontsize=8)
    ax.set_ylabel("voxel F-score x 100 (neighbor tolerance)")
    ax.set_title("Upper bounds: F if errors in one place\nwere fixed perfectly")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 0.93))

    ax = axes[1, 2]
    if {"grasp_pointmap_camframe", "grasp_pointmap_contact_joint_camframe"} <= set(conditions):
        share = by_condition(rows, "grasp_pointmap_contact_joint_camframe", "target_hand_only_share")
        gain = 100 * (by_condition(rows, "grasp_pointmap_contact_joint_camframe", "fscore")
                      - by_condition(rows, "grasp_pointmap_camframe", "fscore"))
        hidden = by_condition(rows, "grasp_pointmap_contact_joint_camframe", "hand_hidden_share")
        points = ax.scatter(100 * share, gain, c=100 * hidden, cmap="viridis", s=18)
        plt.colorbar(points, ax=ax, label="% of hand points hidden from the camera")
        ax.axhline(0, color="0.6", lw=0.8)
        r = np.corrcoef(share, gain)[0, 1]
        ax.set_xlabel("% of true surface near the hand but not near contacts")
        ax.set_ylabel("contact joint - base, voxel F-score x 100")
        ax.set_title(f"Per sample: hand-only surface share\nvs gain from contacts (r = {r:.2f})")
    else:
        ax.axis("off")

    margin_text = f"deeper than {settings['inside_margin_percent']:.2f}% of object size"
    names = ["decoded_gt"] + conditions
    labels = ["target"] + [SHORT[c] for c in conditions]
    ax = axes[0, 3]
    prefix = lambda c: "target_" if c == "decoded_gt" else ""  # noqa: E731
    bins = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 6, "3+")]
    colors = ["#eeeeee", "#f4b6c2", "#d1495b", "#7a1f2e"]
    bottom = np.zeros(len(names))
    for (low, high, label), color in zip(bins, colors):
        share = np.array([100 * np.mean((by_condition(rows, c, prefix(c) + "pierced_fingers") >= low)
                                        & (by_condition(rows, c, prefix(c) + "pierced_fingers") <= high)) for c in names])
        bars = ax.bar(range(len(names)), share, bottom=bottom, color=color, edgecolor="white", label=label)
        ax.bar_label(bars, labels=[f"{v:.0f}" if v >= 4 else "" for v in share], label_type="center", fontsize=7)
        bottom += share
    for i, c in enumerate(names):
        hidden = by_condition(rows, c, prefix(c) + "pierced_fingers_hidden")
        visible = by_condition(rows, c, prefix(c) + "pierced_fingers_visible")
        ax.text(i, 101, f"mean {np.mean(by_condition(rows, c, prefix(c) + 'pierced_fingers')):.2f}\n"
                f"hidden part {np.mean(hidden >= 1) * 100:.0f}%\nvisible part {np.mean(visible >= 1) * 100:.0f}%",
                ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, 122)
    ax.set_xticks(range(len(names)), labels, fontsize=8)
    ax.set_ylabel("% of samples")
    ax.legend(title="fingers cut", fontsize=7, loc="lower right")
    ax.set_title(f"Fingers (palm = 1) the surface cuts into, {margin_text}\n"
                 "text: mean fingers; % of samples cutting a hidden / visible part of the hand", fontsize=9)

    ax = axes[1, 3]
    data = [by_condition(rows, c, prefix(c) + "max_depth_percent") for c in names]
    ax.boxplot(data, showfliers=False)
    for i, values in enumerate(data, 1):
        ax.scatter(np.full(len(values), i) + np.random.default_rng(i).uniform(-.15, .15, len(values)), values, s=6, alpha=.5)
    ax.axhline(settings["inside_margin_percent"], color="0.6", lw=0.8)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    ax.set_ylabel("deepest surface voxel inside the hand (% of object size)")
    ax.set_title("Per sample: how deep the surface goes into the hand\n(grey line: the inside margin)", fontsize=9)

    fig.suptitle(f"Hand vs contact analysis, {settings['samples']} validation views, stage-1 64^3 voxels in the "
                 f"camera-frame target box (1 voxel = {settings['voxel_percent']:.2f}% of object size)", fontsize=12)
    fig.tight_layout()
    fig.savefig(results / "summary.png", dpi=110)
    plt.close(fig)


def project(points, view):
    # Camera frame: x left, y up, z forward (depth). Front = as the camera sees it; side = depth to the right.
    if view == "front":
        return -points[:, 0], points[:, 1], points[:, 2]
    return points[:, 2], points[:, 1], -points[:, 0]


def draw(ax, layers, view):
    """layers: (points, color, size, alpha, label); drawn far-to-near within each layer."""
    for points, color, size, alpha, label in layers:
        if not len(points):
            continue
        u, v, depth = project(points, view)
        order = np.argsort(-depth)
        ax.scatter(u[order], v[order], s=size, c=color, alpha=alpha, linewidths=0, label=label)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def sample_figure(sample_id, record, data_root, eval_dir, template, settings, conditions, out_path):
    radius, margin = settings["radius_percent"] / 100, settings["inside_margin_percent"] / 100
    sample = load_sample(record, data_root, template, max_dist=4 * radius)
    target = np.load(eval_dir / "artifacts/decoded_gt" / sample_id / "stage1.npz")["target"].astype(bool)
    centers = lambda mask: np.argwhere(mask) * VOXEL + VOXEL / 2 - 0.5  # noqa: E731
    inside = sample["hand_sdf"] < -margin
    hand_cloud = np.concatenate([p.sample(4000) for p in sample["components"]])
    columns = ["decoded_gt", *conditions]
    fig, axes = plt.subplots(2, len(columns) + 1, figsize=(4.2 * (len(columns) + 1), 8.4))
    image = Image.open(data_root / record["image_path"]).convert("RGB")
    axes[0, 0].imshow(image); axes[0, 0].set_title("input image"); axes[0, 0].axis("off")
    axes[1, 0].axis("off")
    axes[1, 0].text(0, 0.95, "\n".join([
        "front = camera view, side = depth to the right",
        "grey: correct voxels   red: extra   orange: missing",
        "magenta: predicted inside the hand",
        "green: hand surface   black: contact region",
        "(voxels are drawn over the hand)",
        f"inside = deeper than {100 * margin:.2f}% of object size",
        f"hidden hand points: {100 * sample['hand_hidden_share']:.0f}%"]), va="top", fontsize=9, family="monospace")
    for col, condition in enumerate(columns, 1):
        prediction = np.load(eval_dir / "artifacts" / condition / sample_id / "stage1.npz")["prediction"].astype(bool)
        extra = prediction & ~binary_dilation(target, NEIGHBORS)
        missing = target & ~binary_dilation(prediction, NEIGHBORS)
        correct = prediction & ~extra
        for row, view in enumerate(("front", "side")):
            layers = [(hand_cloud, "#7cc47c", 2, 0.25, "hand")]
            if condition == "decoded_gt":
                layers += [(centers(target), "#888888", 3, 0.6, "target"),
                           (sample["contacts"], "k", 1, 0.5, "contacts")]
            else:
                layers += [(centers(correct & ~inside), "#888888", 3, 0.45, "correct"),
                           (centers(missing), "#f39c12", 5, 0.9, "missing"),
                           (centers(extra & ~inside), "#d62728", 5, 0.9, "extra"),
                           (centers(prediction & inside), "#e000e0", 12, 1.0, "inside hand")]
            draw(axes[row, col], layers, view)
        if condition == "decoded_gt":
            axes[0, col].set_title("target + hand + contacts")
        else:
            n = prediction.sum()
            axes[0, col].set_title(f"{SHORT[condition]}\nextra {extra.sum()}  missing {missing.sum()}  "
                                   f"inside hand {(prediction & inside).sum()} / {n}, "
                                   f"fingers cut {len(np.unique(sample['hand_finger'][prediction & inside]))}", fontsize=9)
    for row in range(2):  # same limits in every panel of a row
        limits = np.array([[*a.get_xlim(), *a.get_ylim()] for a in axes[row, 1:]])
        for a in axes[row, 1:]:
            a.set_xlim(limits[:, 0].min(), limits[:, 1].max()); a.set_ylim(limits[:, 2].min(), limits[:, 3].max())
    fig.suptitle(sample_id, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True, help="An analyze.py radius folder")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=6, help="Per-sample figures to draw")
    args = parser.parse_args()
    rows, summary = read(args.results)
    summary_figure(rows, summary, args.results)
    print("wrote", args.results / "summary.png")
    if not args.samples:
        return
    wp.init()
    conditions = model_conditions(summary)
    pick_from = ("grasp_pointmap_contact_joint_camframe" if "grasp_pointmap_contact_joint_camframe" in conditions
                 else conditions[0])
    contact = [r for r in rows if r["condition"] == pick_from]
    picks = []  # most inside-hand voxels, most hand-only surface, then evenly spread others
    for key in ("inside_hand_voxels", "target_hand_only_share"):
        picks += [r["sample_id"] for r in sorted(contact, key=lambda r: -r[key])[:2]]
    others = [r["sample_id"] for r in contact if r["sample_id"] not in picks]
    picks += others[::max(1, len(others) // max(1, args.samples - len(picks)))][:max(0, args.samples - len(picks))]
    records = load_records(args.data_root, picks, args.results.parent / "records.json")
    template = dict(np.load(args.data_root / "grasp_views/hand_template.npz"))
    (args.results / "samples").mkdir(exist_ok=True)
    for sample_id in dict.fromkeys(picks):
        path = args.results / "samples" / f"{sample_id}.png"
        sample_figure(sample_id, records[sample_id], args.data_root, Path(summary["settings"]["eval_dir"]), template,
                      summary["settings"], model_conditions(summary), path)
        print("wrote", path)


if __name__ == "__main__":
    main()
