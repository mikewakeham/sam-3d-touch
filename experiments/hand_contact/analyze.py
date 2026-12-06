"""Where stage-1 shape errors sit relative to the grasping hand and the contacts, per evaluated condition."""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import types
from pathlib import Path

import numpy as np
import trimesh
import warp as wp
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "data_generation/general"))
sys.modules.setdefault("fpsample", types.ModuleType("fpsample"))  # make_hand_points imports it for fps() only
from make_hand_points import posed_hand  # noqa: E402

wp.config.quiet = True

RES = 64
VOXEL = 1.0 / RES  # camera-frame target box: longest extent 1, voxel grid over [-0.5, 0.5]^3
NEIGHBORS = np.ones((3, 3, 3), bool)  # F-score tolerance: a voxel counts as matched if a neighbor is occupied
SKIPPED_CONDITIONS = ("official",)  # canonical frame, not the camera-frame target box
REGIONS = ("contact", "hand_only", "far")
CALIBRATION_MARGINS = (0.0, 0.5, 1.0, 1.5, 2.0)  # voxels; inside-hand counts at each, to choose the margin
FINGERS = ("palm", "thumb", "index", "middle", "ring", "little")
FINGER_OF_PART = {"palm": 0, "lfmetacarpal": 0, "th": 1, "ff": 2, "mf": 3, "rf": 4, "lf": 5}


@wp.kernel
def signed_distance_kernel(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), max_dist: float,
                           out: wp.array(dtype=float)):
    i = wp.tid()
    # Winding-number sign (Warp default accuracy 2.0, threshold 0.5): robust to the hand parts' small holes.
    q = wp.mesh_query_point_sign_winding_number(mesh, points[i], max_dist, 2.0, 0.5)
    if q.result:
        out[i] = wp.length(wp.mesh_eval_position(mesh, q.face, q.u, q.v) - points[i]) * q.sign
    else:
        out[i] = 1.0e10


def voxel_centers():
    index = np.stack(np.meshgrid(*[np.arange(RES)] * 3, indexing="ij"), -1).reshape(-1, 3)
    return (index + 0.5) * VOXEL - 0.5


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def load_records(data_root, sample_ids, cache):
    if cache.is_file():
        records = json.loads(cache.read_text())
    else:
        wanted, records = set(sample_ids), {}
        with open(data_root / "generated_data/samples_touch_grasp_contact_camframe.jsonl") as file:
            for line in file:
                record = json.loads(line)
                if record["sample_id"] in wanted:
                    records[record["sample_id"]] = record
        cache.write_text(json.dumps(records))
    missing = set(sample_ids) - records.keys()
    if missing:
        raise ValueError(f"No dataset record for {sorted(missing)[:5]}")
    return records


def hand_components(template, view, target_from_object, min_faces=20):
    """The posed hand in the target frame, as closed-ish, consistently oriented pieces (one or more per part).
    Fragments under min_faces faces (stray triangles in the palm mesh) are dropped."""
    vertices, faces, face_part = posed_hand(template, view)
    vertices = transform(vertices, target_from_object)
    components = []
    for part in np.unique(face_part):
        for piece in trimesh.Trimesh(vertices, faces[face_part == part]).split(only_watertight=False):
            if len(piece.faces) < min_faces:
                continue
            trimesh.repair.fix_normals(piece)
            components.append(piece)
    return components


def hand_signed_distance(components, points, max_dist):
    """Signed distance to the union of the hand pieces (negative inside); inf beyond max_dist of every piece."""
    out = np.full(len(points), np.inf)
    for piece in components:
        lower, upper = piece.bounds
        near = np.all((points > lower - max_dist) & (points < upper + max_dist), axis=1)
        if not near.any():
            continue
        mesh = wp.Mesh(points=wp.array(piece.vertices.astype(np.float32), dtype=wp.vec3, device="cpu"),
                       indices=wp.array(piece.faces.astype(np.int32).ravel(), dtype=int, device="cpu"),
                       support_winding_number=True)
        distance = wp.zeros(int(near.sum()), dtype=float, device="cpu")
        wp.launch(signed_distance_kernel, dim=int(near.sum()),
                  inputs=[mesh.id, wp.array(points[near].astype(np.float32), dtype=wp.vec3, device="cpu"),
                          float(max_dist), distance], device="cpu")
        distance = distance.numpy().astype(np.float64)
        distance[distance >= 1.0e9] = np.inf
        out[near] = np.minimum(out[near], distance)
    return out


def load_sample(record, data_root, template, max_dist):
    """Hand signed distance and contact distance at every voxel center, in the camera-frame target box
    (units: object size, the target's longest extent). Also the inputs the figures draw."""
    target = np.load(data_root / record["target_path"])
    target_from_object = target["T_target_from_object"].astype(np.float64)
    target_from_camera = np.linalg.inv(target["T_camera_from_target"].astype(np.float64))
    view = json.loads((data_root / record["grasp_views_path"]).read_text())["views"][int(record["grasp_view_index"])]
    components = hand_components(template, view, target_from_object)
    centers = voxel_centers()
    with np.load(data_root / record["touch_path"]) as touch:
        contacts = transform(touch["points_camera"].astype(np.float64), target_from_camera)
    with np.load((data_root / record["touch_path"]).with_name("hand_points.npz")) as hand:
        hand_points = transform(hand["points_camera"].astype(np.float64), target_from_camera)
        hand_hidden_share = float((hand["point_visibility"] == 0).mean())
        names = [str(n).split("rh_")[1] for n in hand["part_names"]]
        point_finger = np.array([FINGER_OF_PART.get(n, FINGER_OF_PART.get(n[:2])) for n in names])[hand["part_index"]]
        point_hidden = hand["point_visibility"] == 0
    with np.load(data_root / record["full_surface_path"]) as surface:
        surface_points = transform(surface["points_camera"].astype(np.float64), target_from_camera)
    # At least 25% of object size: deeper than every hand part's half-thickness here (13% at most), so voxels deep
    # in the palm still count as inside.
    hand_sdf = hand_signed_distance(components, centers, max(max_dist, 0.25))
    # Voxels inside the hand: finger and camera visibility of the nearest saved hand point.
    hand_finger, hand_hidden = np.full(RES ** 3, -1, np.int8), np.zeros(RES ** 3, bool)
    nearest = cKDTree(hand_points).query(centers[hand_sdf < 0])[1]
    hand_finger[hand_sdf < 0], hand_hidden[hand_sdf < 0] = point_finger[nearest], point_hidden[nearest]
    return dict(
        hand_sdf=hand_sdf.reshape(RES, RES, RES),
        hand_finger=hand_finger.reshape(RES, RES, RES), hand_hidden=hand_hidden.reshape(RES, RES, RES),
        contact_distance=cKDTree(contacts).query(centers, distance_upper_bound=max_dist)[0].reshape(RES, RES, RES),
        components=components, contacts=contacts, hand_points=hand_points, surface_points=surface_points,
        hand_hidden_share=hand_hidden_share,
    )


def regions(sample, radius):
    """0 = within radius of the contact region, 1 = within radius of (or inside) the hand but not of the contacts,
    2 = far from both."""
    out = np.full((RES, RES, RES), 2, np.int8)
    out[sample["hand_sdf"] <= radius] = 1
    out[sample["contact_distance"] <= radius] = 0
    return out


def chamfer(a, b):
    """Mean nearest-neighbor distance between occupied voxel centers, both ways averaged (as evaluation/metrics.py
    symmetric_distance), in % of object size."""
    pa, pb = np.argwhere(a) * VOXEL, np.argwhere(b) * VOXEL
    if not len(pa) or not len(pb):
        return np.nan
    return 100 * float((cKDTree(pb).query(pa)[0].mean() + cKDTree(pa).query(pb)[0].mean()) / 2)


def scores(prediction, target):
    extra = prediction & ~binary_dilation(target, NEIGHBORS)
    missing = target & ~binary_dilation(prediction, NEIGHBORS)
    precision = 1 - extra.sum() / max(prediction.sum(), 1)
    recall = 1 - missing.sum() / max(target.sum(), 1)
    fscore = 2 * precision * recall / max(precision + recall, 1e-12)
    return dict(fscore=float(fscore), precision=float(precision), recall=float(recall),
                chamfer=chamfer(prediction, target)), extra, missing


def hand_penetration(shape, sample, inside_margin):
    """How the shape's surface voxels cut into the hand: fingers (palm counted as one) with a surface voxel deeper
    than the margin, split by whether that part of the hand is hidden from the camera, and the deepest cut."""
    inside = shape & (sample["hand_sdf"] < -inside_margin)
    hidden = inside & sample["hand_hidden"]
    depth = -sample["hand_sdf"][shape]
    return dict(pierced_fingers=len(np.unique(sample["hand_finger"][inside])),
                pierced_fingers_hidden=len(np.unique(sample["hand_finger"][hidden])),
                pierced_fingers_visible=len(np.unique(sample["hand_finger"][inside & ~sample["hand_hidden"]])),
                inside_hand_voxels_hidden=int(hidden.sum()),
                max_depth_percent=100 * float(max(depth.max(initial=0), 0)))


def analyze(prediction, target, sample, region, inside_margin):
    inside = sample["hand_sdf"] < -inside_margin
    row, extra, missing = scores(prediction, target)
    carved = prediction & ~inside
    carved_scores, _, _ = scores(carved, target)
    row.update({f"carved_{key}": value for key, value in carved_scores.items()})
    row["predicted_voxels"] = int(prediction.sum())
    row["inside_hand_voxels"] = int((prediction & inside).sum())
    row["inside_hand_share"] = row["inside_hand_voxels"] / max(row["predicted_voxels"], 1)
    for m in CALIBRATION_MARGINS:
        row[f"inside_hand_voxels_margin{m:g}"] = int((prediction & (sample["hand_sdf"] < -m * VOXEL)).sum())
    row.update(hand_penetration(prediction, sample, inside_margin))
    for index, name in enumerate(REGIONS):
        # Oracle: every wrong voxel in this region fixed (extra removed, missing added), the rest as predicted.
        fixed = (prediction & ~(extra & (region == index))) | (missing & (region == index))
        row[f"oracle_{name}_fscore"] = scores(fixed, target)[0]["fscore"]
        row[f"extra_{name}"] = int((extra & (region == index)).sum())
        row[f"missing_{name}"] = int((missing & (region == index)).sum())
        row[f"predicted_{name}"] = int((prediction & (region == index)).sum())
    return row


def target_row(target, sample, region, inside_margin):
    row = dict(target_voxels=int(target.sum()),
               target_inside_hand_voxels=int((target & (sample["hand_sdf"] < -inside_margin)).sum()),
               hand_hidden_share=sample["hand_hidden_share"])
    for m in CALIBRATION_MARGINS:
        row[f"target_inside_hand_voxels_margin{m:g}"] = int((target & (sample["hand_sdf"] < -m * VOXEL)).sum())
    for index, name in enumerate(REGIONS):
        row[f"target_{name}"] = int((target & (region == index)).sum())
    row.update({f"target_{key}": value for key, value in hand_penetration(target, sample, inside_margin).items()})
    row["target_hand_only_share"] = row["target_hand_only"] / max(row["target_voxels"], 1)
    return row


def init_worker(data_root, eval_dir, records, conditions, radii, margin):
    global WORKER
    wp.init()
    template = dict(np.load(data_root / "grasp_views/hand_template.npz"))
    WORKER = dict(data_root=data_root, eval_dir=eval_dir, records=records, conditions=conditions,
                  radii=radii, margin=margin, template=template)


def analyze_sample(sample_id):
    """Rows for every condition at every radius; the hand is loaded once per sample."""
    w = WORKER
    sample = load_sample(w["records"][sample_id], w["data_root"], w["template"], max_dist=4 * max(w["radii"]))
    target = np.load(w["eval_dir"] / "artifacts" / w["conditions"][0] / sample_id / "stage1.npz")["target"].astype(bool)
    out = {}
    for radius in w["radii"]:
        region = regions(sample, radius)
        base = dict(sample_id=sample_id, **target_row(target, sample, region, w["margin"]))
        out[radius] = []
        for condition in w["conditions"]:
            prediction = np.load(w["eval_dir"] / "artifacts" / condition / sample_id / "stage1.npz")["prediction"]
            out[radius].append(dict(base, condition=condition,
                                    **analyze(prediction.astype(bool), target, sample, region, w["margin"])))
    return sample_id, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True, help="evaluation.evaluate output directory")
    parser.add_argument("--output-dir", type=Path, help="Default: <eval-dir>/hand_contact_analysis")
    parser.add_argument("--radius-voxels", type=float, nargs="+", default=[2.0, 4.0],
                        help="Contact / hand neighborhood radii; one result folder each")
    parser.add_argument("--inside-margin-voxels", type=float, default=1.0,
                        help="A voxel center counts as inside the hand only this far below its surface")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    output_dir = args.output_dir or args.eval_dir / "hand_contact_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = [s["sample_id"] for s in json.loads((args.eval_dir / "selected_samples.json").read_text())]
    # decoded_gt first: its stage1.npz holds the target every condition is scored against.
    conditions = sorted((d.name for d in (args.eval_dir / "artifacts").iterdir()
                         if d.is_dir() and d.name not in SKIPPED_CONDITIONS), key=lambda c: (c != "decoded_gt", c))
    if conditions[:1] != ["decoded_gt"]:
        raise ValueError("No decoded_gt artifacts in the evaluation directory")
    # Only samples every condition has, so every average is over the same views.
    sample_ids = [s for s in selected
                  if all((args.eval_dir / "artifacts" / c / s / "stage1.npz").is_file() for c in conditions)]
    print(f"{len(sample_ids)} of {len(selected)} selected samples have every condition: {conditions}", flush=True)
    sample_ids = sample_ids[:args.max_samples]
    records = load_records(args.data_root, sample_ids, output_dir / "records.json")
    radii, margin = [r * VOXEL for r in args.radius_voxels], args.inside_margin_voxels * VOXEL

    rows = {radius: {} for radius in radii}
    initargs = (args.data_root, args.eval_dir, records, conditions, radii, margin)
    with mp.get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=initargs) as pool:
        for number, (sample_id, out) in enumerate(pool.imap_unordered(analyze_sample, sample_ids), 1):
            for radius in radii:
                rows[radius][sample_id] = out[radius]
            print(f"[{number}/{len(sample_ids)}] {sample_id}", flush=True)

    for radius, voxels in zip(radii, args.radius_voxels):
        result_dir = output_dir / f"radius{voxels:g}"
        result_dir.mkdir(exist_ok=True)
        ordered = [row for sample_id in sample_ids for row in rows[radius][sample_id]]
        with open(result_dir / "per_sample.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(ordered[0]))
            writer.writeheader()
            writer.writerows(ordered)
        summary = summarize(ordered, conditions)
        summary["settings"] = dict(samples=len(sample_ids), objects=len({records[s]["object_id"] for s in sample_ids}),
                                   conditions=conditions, radius_percent=100 * radius,
                                   inside_margin_percent=100 * margin, voxel_percent=100 * VOXEL,
                                   eval_dir=str(args.eval_dir))
        (result_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"wrote {result_dir}", flush=True)


def summarize(rows, conditions):
    summary = {}
    for condition in conditions:
        subset = [r for r in rows if r["condition"] == condition]
        mean = lambda key: float(np.mean([r[key] for r in subset]))  # noqa: E731
        total = lambda key: int(sum(r[key] for r in subset))  # noqa: E731
        entry = {key: mean(key) for key in ("fscore", "chamfer", "carved_fscore", "carved_chamfer", "inside_hand_share",
                                             *[f"oracle_{n}_fscore" for n in REGIONS])}
        entry["samples_with_inside_hand"] = float(np.mean([r["inside_hand_voxels"] > 0 for r in subset]))
        entry.update(penetration_summary(subset, ""))
        extra, missing = sum(total(f"extra_{n}") for n in REGIONS), sum(total(f"missing_{n}") for n in REGIONS)
        for name in REGIONS:
            entry[f"extra_share_{name}"] = total(f"extra_{name}") / max(extra, 1)
            entry[f"missing_share_{name}"] = total(f"missing_{name}") / max(missing, 1)
            # Rates inside each region: wrong voxels there over voxels there.
            entry[f"extra_rate_{name}"] = total(f"extra_{name}") / max(total(f"predicted_{name}"), 1)
            entry[f"missing_rate_{name}"] = total(f"missing_{name}") / max(total(f"target_{name}"), 1)
        summary[condition] = entry
    target = [r for r in rows if r["condition"] == conditions[0]]
    summary["target"] = dict(
        inside_hand_voxels_total=int(sum(r["target_inside_hand_voxels"] for r in target)),
        samples_with_inside_hand=float(np.mean([r["target_inside_hand_voxels"] > 0 for r in target])),
        **penetration_summary(target, "target_"),
        **{f"share_{n}": sum(r[f"target_{n}"] for r in target) / sum(r["target_voxels"] for r in target)
           for n in REGIONS},
    )
    return summary


def penetration_summary(rows, prefix):
    values = lambda key: np.array([r[prefix + key] for r in rows])  # noqa: E731
    return dict(pierced_fingers=float(values("pierced_fingers").mean()),
                pierced_fingers_hidden=float(values("pierced_fingers_hidden").mean()),
                pierced_fingers_visible=float(values("pierced_fingers_visible").mean()),
                samples_pierced_1=float(np.mean(values("pierced_fingers") >= 1)),
                samples_pierced_2=float(np.mean(values("pierced_fingers") >= 2)),
                samples_pierced_hidden=float(np.mean(values("pierced_fingers_hidden") >= 1)),
                max_depth_percent_median=float(np.median(values("max_depth_percent"))))


if __name__ == "__main__":
    main()
