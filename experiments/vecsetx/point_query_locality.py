"""Point-query vs learnable-query VecSetX on hands: how local each token's attention is, and hand reconstruction."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from experiments.vecsetx.out_of_sphere import decode_case, load_hands, quantiles
from experiments.vecsetx.reconstruct import make_grid, reconstruction_metrics
from sam3d_objects.model.backbone.dit.embedder.touch import TouchEncoder
from sam3d_objects.model.backbone.dit.embedder.vecsetx import autoencoder as vecsetx

REPO_ID = "Zbalpha/VecSetX"
# Each checkpoint at the commit that added it: the learnable one is the snapshot the touch encoder already loads.
MODELS = {
    "learnable": (vecsetx.learnable_vec1024x32_dim1024_depth24_nb,
                  "learnable_vec1024x32_dim1024_depth24_sdf_nb/checkpoint-125.pth",
                  "5fb84917189d2bee8392404f833f42ca5c067e0b"),
    "point": (vecsetx.point_vec1024x32_dim1024_depth24_nb,
              "point_vec1024x32_dim1024_depth24_sdf_nb/checkpoint-110.pth",
              "3f82c587b66a45b33b257be1090ea00372ae9388"),
}
SEED_RADII = (0.25, 0.5)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hands", type=int, default=100, help="hand clouds, one random view per object")
    parser.add_argument("--decode-hands", type=int, default=40, help="hands in the reconstruction test")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--metric-points", type=int, default=32768)
    parser.add_argument("--block-size", type=int, default=100000)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_model(name, device):
    constructor, filename, revision = MODELS[name]
    model = constructor()
    checkpoint = torch.load(hf_hub_download(REPO_ID, filename, revision=revision), map_location="cpu",
                            weights_only=False)
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    return model.to(device).eval().requires_grad_(False)


def queries(model, points):
    """The encoder's cross-attention queries for one hand [N, 3]: learned vectors, or the embedded farthest-point
    seeds (as VecSetX's subsample, but from a fixed start so the seeds are reproducible)."""
    if model.query_type == "learnable":
        return model.latents.weight, None
    from pytorch3d.ops import sample_farthest_points
    seeds, _ = sample_farthest_points(points[None], K=model.num_latents, random_start_point=False)
    return model.point_embed(seeds)[0], seeds[0]


def token_locality(model, points):
    """Per token, from the encoder's cross-attention weights over the hand's points (unit-normalized hand, so
    distances are in hand radii): spread of the head-averaged weights, mean per-head spread, and for point queries
    the centroid's offset from the seed and the attention mass within SEED_RADII of the seed."""
    attention = model.cross_attend_blocks[0]
    layer = attention.fn
    query, seeds = queries(model, points)
    q = layer.to_q(attention.norm(query))
    k, _ = layer.to_kv(model.point_embed(points[None])[0]).chunk(2, dim=-1)
    q = q.view(len(q), layer.heads, -1).transpose(0, 1)
    k = k.view(len(k), layer.heads, -1).transpose(0, 1)
    weights = (q @ k.transpose(1, 2) * layer.scale).softmax(-1)  # [heads, tokens, points]

    def spread(w):
        mean = w @ points
        return ((w @ points.square().sum(-1, keepdim=True)).squeeze(-1) - mean.square().sum(-1)).clamp_min(0).sqrt(), mean

    head_spread, _ = spread(weights)
    mixed = weights.mean(0)
    mixed_spread, centroid = spread(mixed)
    result = {"mixed_spread": mixed_spread, "head_spread": head_spread.mean(0)}
    if seeds is not None:
        result["seed_offset"] = (centroid - seeds).norm(dim=-1)
        distance = torch.cdist(seeds, points)
        for radius in SEED_RADII:
            near = (distance < radius).float()
            result[f"seed_mass_{radius:g}"] = (mixed * near).sum(-1)
            result[f"seed_mass_{radius:g}_uniform"] = near.mean(-1)  # same share with attention spread evenly
    return result


def locality_test(model, unit, device):
    rows = {}
    reference = []
    for points in unit:
        points = points.to(device)
        # Spread of the whole hand, i.e. what a token attending to every point equally would show.
        reference.append(float((points - points.mean(0)).square().sum(-1).mean().sqrt()))
        for key, values in token_locality(model, points).items():
            rows.setdefault(key, []).append(values.float().cpu())
    summary = {key: quantiles(torch.cat(values), (0.1, 0.5, 0.9)) for key, values in rows.items()}
    summary["whole_hand_spread"] = quantiles(reference, (0.1, 0.5, 0.9))
    return summary


def decode_test(model, hands, unit, args, device):
    unit_grid = make_grid(args.resolution, device)
    rows = []
    for index in range(min(args.decode_hands, len(hands))):
        mesh, _, _ = decode_case(model, unit[index], args, device, unit_grid)
        row = {"sample_id": hands[index][0], "failed": mesh is None}
        if mesh is not None:
            row.update(reconstruction_metrics(mesh, unit[index].numpy(), args.metric_points, args.seed, symmetric=True))
        rows.append(row)
    ok = [row for row in rows if not row["failed"]]
    keys = ("input_to_reconstruction_mean", "reconstruction_to_input_mean", "chamfer_l2")
    return {"hands": len(rows), "failed": len(rows) - len(ok),
            **({key: float(np.median([row[key] for row in ok])) for key in keys} if ok else {})}, rows


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    hands, skipped = load_hands(args.data_config, args.split, args.hands, args.seed)
    if len(hands) < 5:
        raise ValueError(f"Only {len(hands)} hand clouds found ({skipped} views skipped)")
    print(f"hands: {len(hands)} ({skipped} views without hand_points.npz skipped)", flush=True)
    pointmap = torch.from_numpy(np.stack([points for _, points in hands]))
    unit, _, _ = TouchEncoder.normalize_points_for_vecsetx(pointmap, torch.ones(pointmap.shape[:2], dtype=torch.bool))

    results = {"args": {key: str(value) for key, value in vars(args).items()}, "hands": len(hands),
               "skipped_views": skipped}
    all_rows = {}
    for name in MODELS:
        model = load_model(name, device)
        with torch.inference_mode():
            locality = locality_test(model, unit, device)
            decode, all_rows[name] = decode_test(model, hands, unit, args, device)
        results[name] = {"locality": locality, "decode": decode}
        print(json.dumps({name: results[name]}, indent=1), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    results["seconds"] = time.time() - start
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=1))
    (args.output_dir / "decode_rows.json").write_text(json.dumps(all_rows, indent=1))
    print(f"done in {results['seconds']:.0f}s -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
