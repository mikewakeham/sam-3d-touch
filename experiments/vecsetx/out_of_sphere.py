"""Frozen VecSetX on hand clouds outside the unit sphere: shift sensitivity, encode-decode shape, position probe."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import trimesh

from dataloader import load_data_config
from experiments.vecsetx.reconstruct import encode_and_decode, make_grid, make_mesh, reconstruction_metrics
from train import amp
from sam3d_objects.model.backbone.dit.embedder.touch import TouchEncoder

SCALES = (1.5, 2.0, 3.0, 4.0)
SHIFTS = (0.5, 1.0, 2.0)
SENSITIVITY_SHIFTS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
EXTENT_BINS = (1.0, 1.5, 2.0, 3.0, 5.0, math.inf)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hands", type=int, default=200, help="hand clouds, one random view per object")
    parser.add_argument("--decode-hands", type=int, default=40, help="hands in the encode-decode test")
    parser.add_argument("--sensitivity-hands", type=int, default=40, help="hands in the shift-sensitivity test")
    parser.add_argument("--probe-transforms", type=int, default=16, help="random scale/shift copies per hand")
    parser.add_argument("--save-meshes", type=int, default=3, help="hands whose decoded meshes are saved")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--metric-points", type=int, default=32768)
    parser.add_argument("--block-size", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_hands(config_path, split, count, seed):
    """One random view per object of the split: the hand cloud in the pointmap's normalized frame."""
    dataset = load_data_config(config_path)["dataset"]
    root = Path(dataset["root"])

    def resolve(path):
        return Path(path) if Path(path).is_absolute() else root / path

    with open(resolve(dataset["split_file"])) as file:
        object_ids = set(json.load(file)[split])
    views = {}
    with open(resolve(dataset["manifest"])) as file:
        for line in file:
            record = json.loads(line)
            if record["object_id"] in object_ids:
                views.setdefault(record["object_id"], []).append(record)
    rng = random.Random(seed)
    order = sorted(views)
    rng.shuffle(order)
    hands, skipped = [], 0
    for object_id in order:
        if len(hands) == count:
            break
        record = rng.choice(sorted(views[object_id], key=lambda r: r["sample_id"]))
        path = resolve(record["touch_path"]).with_name("hand_points.npz")
        try:
            with np.load(path, allow_pickle=False) as data:
                points = data["joint_points_pre_encoder"].astype(np.float32)
        except (FileNotFoundError, KeyError):
            skipped += 1
            continue
        if points.shape != (8192, 3) or not np.isfinite(points).all():
            skipped += 1
            continue
        hands.append((record["sample_id"], points))
    return hands, skipped


def encode_tokens(model, clouds, device, precision, batch_size):
    """encode()['x'], the tokens the touch/hand encoder's output projection reads."""
    tokens = []
    for start in range(0, len(clouds), batch_size):
        points = clouds[start:start + batch_size].to(device)
        mask = torch.ones(points.shape[:2], dtype=torch.bool, device=device)
        with torch.no_grad(), amp(device, precision):
            tokens.append(model.encode(points, mask)["x"].float().cpu())
    return torch.cat(tokens)


def quantiles(values, qs=(0.5, 0.95)):
    values = torch.as_tensor(values, dtype=torch.float64).flatten()
    return {f"p{round(q * 100)}": float(torch.quantile(values, q)) for q in qs} | {"max": float(values.max())}


def range_summary(points, centers, radii):
    norms = points.norm(dim=-1)
    return {
        "point_norm": quantiles(norms),
        "per_hand_max_norm": quantiles(norms.amax(1)),
        "share_points_outside_unit_sphere": float((norms > 1).float().mean()),
        "share_hands_reaching_outside": float((norms.amax(1) > 1).float().mean()),
        "hand_radius": quantiles(radii),
        "hand_center_norm": quantiles(centers.norm(dim=-1)),
    }


def relative_change(tokens, reference):
    return ((tokens - reference).flatten(1).norm(dim=1) / reference.flatten(1).norm(dim=1)).tolist()


def shift_sensitivity(model, unit, args, device):
    """Relative token change when the unit-sphere hand is shifted along each axis (PointEmbed's lowest
    frequency has period 2, so a shift of 2 changes only the raw-coordinate channel)."""
    base = encode_tokens(model, unit, device, args.precision, args.batch_size)
    result = {"different_hand": float(np.mean(relative_change(base.roll(1, 0), base)))}
    for distance in SENSITIVITY_SHIFTS:
        changes = []
        for axis in range(3):
            offset = torch.zeros(3)
            offset[axis] = distance
            changes += relative_change(encode_tokens(model, unit + offset, device, args.precision, args.batch_size), base)
        result[f"shift_{distance:g}"] = float(np.mean(changes))
    return result


def decode_case(model, points, args, device, unit_grid):
    """Encode, decode on a cube around the cloud (the grid scales with it), mesh back in the cloud's frame."""
    low, high = points.min(0).values, points.max(0).values
    center = (low + high) / 2
    half = float((high - low).max()) / 2 * 1.1
    grid = unit_grid * half + center.to(device)
    mask = torch.ones((1, points.shape[0]), dtype=torch.bool, device=device)
    with amp(device, args.precision):
        _, _, output = encode_and_decode(model, points[None].to(device), mask, grid, args.block_size)
    mesh, sdf_min, sdf_max = make_mesh(output[0], args.resolution)
    if mesh is not None and len(mesh.faces) == 0:
        mesh = None
    if mesh is not None:
        mesh.vertices = mesh.vertices * half + center.numpy()
    return mesh, sdf_min, sdf_max


def decode_test(model, hands, unit, pointmap, radii, args, device):
    unit_grid = make_grid(args.resolution, device)
    rng = np.random.default_rng(args.seed)
    rows = []
    for index in range(min(args.decode_hands, len(hands))):
        direction = rng.normal(size=3)
        direction = torch.from_numpy(direction / np.linalg.norm(direction)).float()
        cases = [("unit", unit[index], 1.0)]
        cases += [(f"scale_{s:g}", unit[index] * s, s) for s in SCALES]
        cases += [(f"shift_{d:g}", unit[index] + direction * d, 1.0) for d in SHIFTS]
        cases.append(("pointmap", pointmap[index], float(radii[index])))
        for name, points, size in cases:
            mesh, sdf_min, sdf_max = decode_case(model, points, args, device, unit_grid)
            row = {"sample_id": hands[index][0], "case": name, "size": size,
                   "extent": float(points.norm(dim=-1).max()), "sdf_min": sdf_min, "sdf_max": sdf_max,
                   "failed": mesh is None}
            if mesh is not None:
                metrics = reconstruction_metrics(mesh, points.numpy(), args.metric_points, args.seed, symmetric=True)
                # In units of the hand's own radius, so every case is compared at the same relative size.
                row.update({key: value / size for key, value in metrics.items() if key.endswith(("_mean", "_p95"))})
                row["chamfer_l2"] = metrics["chamfer_l2"] / size ** 2
                if index < args.save_meshes:
                    mesh.export(args.output_dir / "meshes" / f"{hands[index][0]}_{name}.ply")
            if index < args.save_meshes:
                trimesh.PointCloud(points.numpy()).export(args.output_dir / "meshes" / f"{hands[index][0]}_{name}_input.ply")
            rows.append(row)
        print(f"decode {index + 1}/{min(args.decode_hands, len(hands))}", flush=True)
    summary = {}
    for name in dict.fromkeys(row["case"] for row in rows):
        case_rows = [row for row in rows if row["case"] == name]
        ok = [row for row in case_rows if not row["failed"]]
        summary[name] = {
            "hands": len(case_rows), "failed": len(case_rows) - len(ok),
            "extent_median": float(np.median([row["extent"] for row in case_rows])),
            **({key: float(np.median([row[key] for row in ok])) for key in
                ("input_to_reconstruction_mean", "reconstruction_to_input_mean", "chamfer_l2")} if ok else {}),
        }
    return summary, rows


def probe_samples(unit, centers, radii, count, seed):
    """Per hand: a quarter of the copies inside the unit sphere, the rest log-uniform scale 0.3-4 and shift 0-3,
    plus the real pointmap-frame cloud (scale = hand radius, shift = hand center). Targets: shift and log scale."""
    generator = torch.Generator().manual_seed(seed)
    clouds, targets, hand_index, kind = [], [], [], []
    inside = count // 4
    for index in range(len(unit)):
        for copy in range(count):
            direction = torch.randn(3, generator=generator)
            direction /= direction.norm()
            if copy < inside:
                scale = 0.3 + 0.6 * torch.rand((), generator=generator)
                distance = (1 - scale) * torch.rand((), generator=generator)
            else:
                scale = torch.exp(math.log(0.3) + (math.log(4) - math.log(0.3)) * torch.rand((), generator=generator))
                distance = 3 * torch.rand((), generator=generator)
            shift = direction * distance
            clouds.append(unit[index] * scale + shift)
            targets.append(torch.cat((shift, scale.log()[None])))
            hand_index.append(index)
            kind.append("random")
        clouds.append(unit[index] * radii[index] + centers[index])
        targets.append(torch.cat((centers[index], radii[index].log()[None])))
        hand_index.append(index)
        kind.append("pointmap")
    clouds = torch.stack(clouds)
    return clouds, torch.stack(targets), torch.tensor(hand_index), np.array(kind), clouds.norm(dim=-1).amax(1)


def ridge_predict(train_x, train_y, test_x, alpha):
    """Dual-form ridge (features >> samples), alpha relative to the mean kernel diagonal."""
    mean_x, mean_y = train_x.mean(0), train_y.mean(0)
    a = (train_x - mean_x).double()
    kernel = a @ a.T
    ridge = alpha * kernel.diagonal().mean()
    dual = torch.linalg.solve(kernel + ridge * torch.eye(len(a), dtype=a.dtype), (train_y - mean_y).double())
    return ((test_x - mean_x).double() @ a.T @ dual).float() + mean_y


def mlp_predict(train_x, train_y, val_x, val_y, test_x, device, seed, epochs=300):
    torch.manual_seed(seed)
    mean, std = train_x.mean(0), train_x.std(0).clamp_min(1e-6)
    y_mean, y_std = train_y.mean(0), train_y.std(0).clamp_min(1e-6)
    prepare = lambda x: ((x - mean) / std).to(device)
    tx, vx, sx = prepare(train_x), prepare(val_x), prepare(test_x)
    ty, vy = ((train_y - y_mean) / y_std).to(device), ((val_y - y_mean) / y_std).to(device)
    model = nn.Sequential(nn.Linear(tx.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                          nn.Linear(256, ty.shape[1])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state = math.inf, None
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(tx), device=device).split(256):
            loss = (model(tx[batch]) - ty[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(vx) - vy).square().mean())
        if val_loss < best:
            best, best_state = val_loss, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        return model(sx).cpu() * y_std + y_mean


def probe_errors(prediction, target, extent, kind):
    shift_error = (prediction[:, :3] - target[:, :3]).norm(dim=1)
    scale_error = (prediction[:, 3] - target[:, 3]).abs()
    result, low = {}, 0.0
    for high in EXTENT_BINS:
        chosen = (extent > low) & (extent <= high) & torch.from_numpy(kind == "random")
        if chosen.any():
            result[f"extent_{low:g}-{high:g}"] = {
                "samples": int(chosen.sum()), "shift_error_median": float(shift_error[chosen].median()),
                "log_scale_error_median": float(scale_error[chosen].median())}
        low = high
    chosen = torch.from_numpy(kind == "pointmap")
    if chosen.any():
        result["pointmap_frame"] = {
            "samples": int(chosen.sum()), "shift_error_median": float(shift_error[chosen].median()),
            "log_scale_error_median": float(scale_error[chosen].median())}
    return result


def probe_test(model, unit, centers, radii, args, device):
    clouds, targets, hand_index, kind, extent = probe_samples(unit, centers, radii, args.probe_transforms, args.seed)
    features = encode_tokens(model, clouds, device, args.precision, args.batch_size).flatten(1)
    order = torch.randperm(len(unit), generator=torch.Generator().manual_seed(args.seed))
    test_hands = order[: max(1, len(unit) // 5)]
    val_hands = order[len(test_hands): len(test_hands) + max(1, len(unit) // 5)]
    test = torch.isin(hand_index, test_hands)
    val = torch.isin(hand_index, val_hands)
    fit = ~test & ~val
    train = ~test
    alphas = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    val_losses = [float((ridge_predict(features[fit], targets[fit], features[val], alpha) - targets[val]).square().mean())
                  for alpha in alphas]
    alpha = alphas[int(np.argmin(val_losses))]
    ridge = ridge_predict(features[train], targets[train], features[test], alpha)
    mlp = mlp_predict(features[fit], targets[fit], features[val], targets[val], features[test], device, args.seed)
    baseline = targets[train].mean(0).expand(int(test.sum()), -1)
    test_kind = kind[test.numpy()]
    return {
        "samples": len(clouds), "train_samples": int(train.sum()), "test_samples": int(test.sum()),
        "ridge_alpha": alpha,
        "ridge": probe_errors(ridge, targets[test], extent[test], test_kind),
        "mlp": probe_errors(mlp, targets[test], extent[test], test_kind),
        "predict_mean": probe_errors(baseline, targets[test], extent[test], test_kind),
    }


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    (args.output_dir / "meshes").mkdir(parents=True, exist_ok=True)
    start = time.time()

    hands, skipped = load_hands(args.data_config, args.split, args.hands, args.seed)
    if len(hands) < 5:
        raise ValueError(f"Only {len(hands)} hand clouds found ({skipped} views skipped)")
    print(f"hands: {len(hands)} ({skipped} views without hand_points.npz skipped)", flush=True)
    pointmap = torch.from_numpy(np.stack([points for _, points in hands]))
    mask = torch.ones(pointmap.shape[:2], dtype=torch.bool)
    unit, centers, scales = TouchEncoder.normalize_points_for_vecsetx(pointmap, mask)
    centers, radii = centers.reshape(-1, 3), (1 / scales).reshape(-1)

    encoder = TouchEncoder(encoder_name="vecsetx", trainable=False).to(device).eval()
    encoder.requires_grad_(False)
    model = encoder.encoder

    results = {"args": {key: str(value) for key, value in vars(args).items()}, "hands": len(hands),
               "skipped_views": skipped, "range": range_summary(pointmap, centers, radii)}
    print(json.dumps({"range": results["range"]}, indent=1), flush=True)
    with torch.inference_mode():
        results["shift_sensitivity"] = shift_sensitivity(model, unit[: args.sensitivity_hands], args, device)
        print(json.dumps({"shift_sensitivity": results["shift_sensitivity"]}, indent=1), flush=True)
        results["decode"], decode_rows = decode_test(model, hands, unit, pointmap, radii, args, device)
        print(json.dumps({"decode": results["decode"]}, indent=1), flush=True)
    results["probe"] = probe_test(model, unit, centers, radii, args, device)
    print(json.dumps({"probe": results["probe"]}, indent=1), flush=True)
    results["seconds"] = time.time() - start
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=1))
    (args.output_dir / "decode_rows.json").write_text(json.dumps(decode_rows, indent=1))
    print(f"done in {results['seconds']:.0f}s -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
