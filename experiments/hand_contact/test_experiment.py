"""Checks for analyze.py: hand geometry against independent references, then known injected errors."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
import warp as wp
from scipy.ndimage import binary_dilation

from analyze import (FINGERS, RES, VOXEL, analyze, hand_penetration, hand_signed_distance,
                                   load_records, load_sample,
                                   regions, scores, voxel_centers)

wp.init()
parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, required=True)
parser.add_argument("--eval-dir", type=Path, required=True, help="evaluation.evaluate output directory")
parser.add_argument("--samples", type=int, default=4)
args = parser.parse_args()
data_root, eval_dir = args.data_root, args.eval_dir
sample_ids = [s["sample_id"] for s in json.loads((eval_dir / "selected_samples.json").read_text())][:args.samples]
(eval_dir / "hand_contact_analysis").mkdir(exist_ok=True)
records = load_records(data_root, sample_ids, eval_dir / "hand_contact_analysis/records_test.json")
template = dict(np.load(data_root / "grasp_views/hand_template.npz"))
radius, margin = 2 * VOXEL, VOXEL
rng = np.random.default_rng(0)
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


for sample_id in sample_ids:
    print(f"\n== {sample_id}")
    sample = load_sample(records[sample_id], data_root, template, max_dist=8 * radius)
    pieces = sample["components"]

    # 1. Warp signed distance vs trimesh on the closed pieces: sign vs contains(), magnitude vs closest point.
    sign_agree, dist_err = [], []
    for piece in [p for p in pieces if p.is_watertight][:6]:
        lower, upper = piece.bounds
        points = rng.uniform(lower - 0.02, upper + 0.02, (2000, 3))
        warp_sdf = hand_signed_distance([piece], points, 1.0)
        sign_agree.append(np.mean((warp_sdf < 0) == piece.contains(points)))
        dist_err.append(np.abs(np.abs(warp_sdf) - trimesh.proximity.closest_point(piece, points)[1]).max())
    check("winding-number inside test matches trimesh on closed pieces", min(sign_agree) > 0.995,
          f"worst agreement {min(sign_agree):.4f}")
    check("signed distance magnitude matches trimesh closest point", max(dist_err) < 1e-4,
          f"worst error {100 * max(dist_err):.5f}% of object size")
    # Closed pieces: positive volume. Open pieces (volume is undefined): normals point away from the piece center.
    outward = [p.volume > 0 if p.is_watertight else
               np.mean(np.einsum("ij,ij->i", p.face_normals, p.triangles_center - p.centroid)) > 0 for p in pieces]
    check("every hand piece is oriented outward", all(outward),
          f"{len(pieces)} pieces, {sum(not p.is_watertight for p in pieces)} open")

    # 2. Saved hand points lie on the rebuilt hand surface.
    # Per piece, not the union: parts overlap at the joints, so a point on one part can be inside another.
    on_hand = np.min([np.abs(hand_signed_distance([p], sample["hand_points"], 1.0)) for p in pieces], axis=0)
    check("saved hand points lie on the rebuilt hand", np.percentile(on_hand, 99) < 0.002,
          f"p99 |distance| {100 * np.percentile(on_hand, 99):.3f}% of object size")
    # 3. Contacts are where the hand touches: close to the hand surface, not deep inside it.
    at_contacts = hand_signed_distance(pieces, sample["contacts"], 1.0)
    check("contact points sit at the hand surface", np.percentile(np.abs(at_contacts), 90) < 2 * VOXEL,
          f"median {100 * np.median(at_contacts):.2f}%, p90 |d| {100 * np.percentile(np.abs(at_contacts), 90):.2f}% of object size")
    # 4. The true object surface is almost never inside the hand.
    surface_sdf = hand_signed_distance(pieces, sample["surface_points"], 1.0)
    # The settled rendered hand can press slightly into the object, so a little true surface inside is real data.
    check("ground-truth surface is (almost) outside the hand", np.mean(surface_sdf < -margin) < 0.01,
          f"{100 * np.mean(surface_sdf < -margin):.3f}% of surface points deeper than 1 voxel")

    # 5. Injected errors on the decoded target, where the right answer is known.
    target = np.load(eval_dir / "artifacts/decoded_gt" / sample_id / "stage1.npz")["target"].astype(bool)
    region = regions(sample, radius)
    inside = sample["hand_sdf"] < -margin
    exact = analyze(target, target, sample, region, margin)
    check("prediction = target gives F-score 1 and Chamfer 0", exact["fscore"] == 1 and exact["chamfer"] == 0)
    depth = -sample["hand_sdf"][target]
    print("     target voxels with center inside the hand, by depth: " + ", ".join(
        f">{m:g} voxel: {int((depth > m * VOXEL).sum())}" for m in (0, 0.5, 1, 1.5, 2)))

    blob = inside & ~binary_dilation(target, np.ones((3, 3, 3), bool))
    if blob.sum() >= 5:
        injected = analyze(target | blob, target, sample, region, margin)
        check("voxels injected inside the hand are all counted", injected["inside_hand_voxels"] - exact["inside_hand_voxels"] == blob.sum(),
              f"{blob.sum()} injected")
        check("they are all extra voxels, in the hand or contact regions",
              injected["extra_hand_only"] + injected["extra_contact"] == blob.sum() and injected["extra_far"] == 0)
        check("carving them out gives the same scores as carving the target alone",
              injected["fscore"] < 1 and all(injected[k] == exact[k] for k in ("carved_fscore", "carved_chamfer")),
              f"F {injected['fscore']:.4f} -> carved {injected['carved_fscore']:.4f}, target carved {exact['carved_fscore']:.4f}")
        # Per finger: put the blob in one finger only; that finger, and only it, becomes pierced.
        finger = blob & (sample["hand_finger"] == np.bincount(sample["hand_finger"][blob]).argmax())
        one = hand_penetration(target | finger, sample, margin)
        base_fingers = set(np.unique(sample["hand_finger"][target & inside]))
        name = FINGERS[int(sample["hand_finger"][finger][0])]
        check(f"a blob in one finger ({name}) pierces that finger only",
              one["pierced_fingers"] == len(base_fingers | {int(sample["hand_finger"][finger][0])})
              and one["max_depth_percent"] >= exact["max_depth_percent"],
              f"target {exact['pierced_fingers']} -> {one['pierced_fingers']} fingers, "
              f"hidden {one['pierced_fingers_hidden']}, deepest {one['max_depth_percent']:.1f}%")
    else:
        print("skip  injection inside hand (hand volume too small in the grid)")
    labels = sample["hand_finger"][sample["hand_sdf"] < 0]
    check("every voxel inside the hand gets a finger label", (labels >= 0).all(),
          "voxels per finger: " + ", ".join(f"{FINGERS[f]} {(labels == f).sum()}" for f in range(len(FINGERS))))
    # Hidden labels come from the saved per-point visibility; the hidden share inside should be in the same range.
    print(f"     hidden share: hand points {100 * sample['hand_hidden_share']:.0f}%, "
          f"voxels inside the hand {100 * sample['hand_hidden'][sample['hand_sdf'] < 0].mean():.0f}%")

    hand_only_target = target & (region == 1)
    if hand_only_target.sum() >= 10:
        removed = analyze(target & ~hand_only_target, target, sample, region, margin)
        # With the one-voxel tolerance only voxels with no kept neighbor count as missing, so the count can be
        # below the number removed; none may land outside the hand-only region.
        check("removing the surface next to the hand counts as missing there and nowhere else",
              removed["missing_contact"] == 0 and removed["missing_far"] == 0
              and removed["missing_hand_only"] <= hand_only_target.sum() and removed["extra_far"] == 0,
              f"missing hand-only {removed['missing_hand_only']}, contact {removed['missing_contact']}, far {removed['missing_far']}")
    shifted = np.zeros_like(target)
    shifted[3:] = target[:-3]  # no wrap-around
    moved = analyze(shifted, target, sample, region, margin)
    check("a 3-voxel shift lowers F-score; Chamfer is positive and at most 3 voxels",
          moved["fscore"] < 1 and 0 < moved["chamfer"] <= 300 * VOXEL + 1e-9,
          f"F {moved['fscore']:.3f}, Chamfer {moved['chamfer']:.2f}% (3 voxels = {300 * VOXEL:.2f}%)")
    check("oracle fixes are bounded: each region alone between as-predicted and 1; all regions together give 1",
          all(moved["fscore"] <= moved[f"oracle_{n}_fscore"] <= 1 for n in ("contact", "hand_only", "far"))
          and scores((shifted & binary_dilation(target, np.ones((3, 3, 3), bool))) | target, target)[0]["fscore"] == 1,
          ", ".join(f"{n} {moved[f'oracle_{n}_fscore']:.3f}" for n in ("contact", "hand_only", "far")))
    check("region shares add up", sum(exact[f"predicted_{n}"] for n in ("contact", "hand_only", "far")) == target.sum())
    print(f"     target voxels by region: contact {(target & (region == 0)).sum()}, "
          f"hand-only {(target & (region == 1)).sum()}, far {(target & (region == 2)).sum()}; "
          f"hidden hand points {100 * sample['hand_hidden_share']:.0f}%")

print(f"\n{len(failures)} failures" + (f": {sorted(set(failures))}" if failures else ""))
sys.exit(1 if failures else 0)
