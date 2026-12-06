import argparse
import gc
import json
import csv
import hashlib
import os
import random
import re
import shutil
import time
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import numpy as np
import torch
import yaml

from evaluation.geometry import load_dataset_mesh
from evaluation.metrics import (
    normalize_mesh, sample_surface, align_mesh, mesh_metrics, voxelize_points,
    symmetric_distance,
)


def read_run(checkpoint_path, data_config=None, split="val"):
    from dataloader import load_data_config

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    with open(checkpoint_path.parent / "config.yaml") as file:
        config = yaml.safe_load(file)
    data = load_data_config(data_config) if data_config else config["data"]
    data["dataset"]["split"] = split
    return checkpoint, config, data


def restore_run(pipeline, checkpoint, device):
    """Call on a freshly loaded pipeline; checkpoints contain adapted weights only."""
    from train import (
        TouchTrainingModel, build_optimizer, disable_pointmap_conditioning,
        disable_visual_conditioning, load_trainable_state_dict, checkpoint_train_scope,
    )

    conditioning = checkpoint.get(
        "conditioning_config", {"no_pointmap": False, "oracle_point_frame": False}
    )
    pose_config = checkpoint.get("pose_training_config")
    if checkpoint_train_scope(checkpoint) == "shape_pose_cross_attention":
        if (not pose_config or pose_config.get("version") != 1
                or pose_config.get("coordinate_frame") != "normalized_sam_camera"
                or pose_config.get("pose_target_convention") != "ScaleShiftInvariant"
                or getattr(pipeline.pose_decoder, "pose_target_convention", None) != pose_config["pose_target_convention"]):
            raise ValueError("Checkpoint pose targets and inference decoder do not match")
    elif pose_config is not None:
        raise ValueError("Pose training metadata requires the pose cross-attention scope")
    if conditioning["no_pointmap"] or conditioning.get("no_visual", False):
        fuser = pipeline.ss_condition_embedder
        if fuser is None:
            fuser = pipeline.backbone.condition_embedder
        if conditioning.get("no_visual", False):
            disable_visual_conditioning(fuser)
        else:
            disable_pointmap_conditioning(fuser)

    touch_encoder = None
    if checkpoint["touch_config"] is not None:
        from sam3d_objects.model.backbone.dit.embedder.touch import TouchEncoder

        config = dict(checkpoint["touch_config"])
        # Early checkpoints predate the explicit use_position field.
        config.setdefault("use_position", any(
            name.startswith("touch_encoder.position_projection.")
            for name in checkpoint["model"]
        ))
        touch_encoder = TouchEncoder(**config).to(device)
    hand_encoder = None
    if checkpoint.get("hand_config") is not None:
        from sam3d_objects.model.backbone.dit.embedder.touch import TouchEncoder

        hand_encoder = TouchEncoder(**checkpoint["hand_config"]).to(device)

    pipeline.ss_generator.requires_grad_(False)
    model = TouchTrainingModel(pipeline.ss_generator, touch_encoder, **conditioning,
                               **checkpoint.get("training_config", {}), pose_training_config=pose_config,
                               hand_encoder=hand_encoder)
    build_optimizer(touch_encoder, pipeline.backbone, argparse.Namespace(
        learning_rate=0.0,
        cross_attention_learning_rate=1.0,
        cross_attention_scope=checkpoint.get("cross_attention_scope", "kv"),
        train_scope=checkpoint_train_scope(checkpoint),
    ), hand_encoder)
    load_trainable_state_dict(model, checkpoint["model"])
    model.load_constant_touch(checkpoint.get("constant_touch"))
    if touch_encoder is not None:
        touch_encoder.eval()
    if hand_encoder is not None:
        hand_encoder.eval()
    return model


def decode_voxels(decoder, latent):
    if not decoder.reshape_input_to_cube:
        latent = decoder.flat_to_cube(latent)
    voxels = decoder(latent) > 0
    return voxels[:, 0]


def parse_args():
    class InputGroup(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            groups = getattr(namespace, "input_groups", [])
            groups.append((self.dest, values))
            namespace.input_groups = groups

    parser = argparse.ArgumentParser()
    runs = parser.add_mutually_exclusive_group(required=True)
    runs.add_argument("--run-dirs", type=Path, nargs="+", action=InputGroup,
                      help="Evaluate best.pt in each directory; repeat after each --data-config")
    runs.add_argument("--checkpoints", type=Path, nargs="+", action=InputGroup,
                      help="Explicit checkpoints with sibling config.yaml; supports data-config groups")
    parser.add_argument("--pipeline-config", type=Path, default=Path("checkpoints/hf/pipeline.yaml"))
    parser.add_argument("--data-config", type=Path, action=InputGroup,
                        help="Data config for following run/checkpoint groups; a single config applies to all runs")
    parser.add_argument("--selection-data-config", type=Path)
    parser.add_argument("--data-root", type=Path,
                      help="Override the dataset root for selection and every run, preserving input settings")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--selection", choices=["random", "hidden"], default="random")
    parser.add_argument("--max-samples", type=int, default=50,
                        help="Objects, --views-per-object views each; 0 selects all")
    parser.add_argument("--views-per-object", type=int, default=1,
                        help="Distinct views per object (all of them if an object has fewer)")
    parser.add_argument("--stage1-only", action="store_true",
                        help="Save stage1.npz only: no Stage 2, mesh metrics or pose scoring")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--metric-workers", type=int, default=0)
    parser.add_argument("--inference-steps", type=int, default=25)
    parser.add_argument("--stage2-inference-steps", type=int, default=25)
    parser.add_argument("--surface-points", type=int, default=1_000_000)
    parser.add_argument("--icp-points", type=int, default=20_000)
    parser.add_argument("--emd-points", type=int, default=2048, help="0 disables optional Sinkhorn distance")
    parser.add_argument("--save-points", type=int, default=8192)
    parser.add_argument("--selection-seed", type=int, default=29)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    groups = vars(args).pop("input_groups")
    configs = [value for key, value in groups if key == "data_config"]
    # Preserve existing single-config commands, including --data-config after the runs.
    # The first config also remains the shared reference/default selection config.
    args.data_config = configs[0] if configs else None
    current = args.data_config if len(configs) <= 1 else None
    pending_config = False
    args.run_data_configs = {}
    for key, value in groups:
        if key == "data_config":
            if len(configs) > 1:
                if pending_config:
                    parser.error("Each --data-config must be followed by a run/checkpoint group")
                current, pending_config = value, True
            continue
        if len(configs) > 1 and current is None:
            parser.error("With multiple data configs, place --data-config before each run/checkpoint group")
        pending_config = False
        setattr(args, key, (getattr(args, key) or []) + value)
        for path in value:
            checkpoint = path / "best.pt" if key == "run_dirs" else path
            identity = str(checkpoint.resolve())
            if identity in args.run_data_configs:
                parser.error(f"Checkpoint appears in more than one group: {checkpoint}")
            args.run_data_configs[identity] = str(current) if current else None
    if pending_config:
        parser.error("The last --data-config has no following run/checkpoint group")
    return args


def run_data_config(args, checkpoint_path):
    config = getattr(args, "run_data_configs", {}).get(str(checkpoint_path.resolve()), args.data_config)
    return Path(config) if config is not None else None


def override_data_root(data, root):
    if root is None:
        return data
    return dict(data, dataset=dict(data["dataset"], root=str(root)))


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def stable_seed(seed, value):
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1_000_001)


def selected_touch_indices(data, contact, radius, points_per_contact):
    start, end = data["offsets"][contact:contact + 2]
    point_ids = data["point_ids"][start:end]
    center = np.flatnonzero(point_ids == data["center_point_ids"][contact])[0]
    eligible = np.flatnonzero(data["geodesic_distance"][start:end] <= radius)
    others = eligible[eligible != center]
    priorities = data["keep_priority"][start + others]
    others = others[np.argsort(priorities)[:points_per_contact - 1]]
    return start + np.concatenate(([center], others))


def hidden_fraction(record, dataset, data_config):
    touch = data_config["touch"]
    if touch.get('source') == 'touch_patches':
        from data_generation.general.sample_touch_patches import select_patch_indices
        with np.load(dataset.resolve_path(record['touch_path']), allow_pickle=False) as data:
            indices = select_patch_indices(data, touch['contacts']['count'],
                                           touch['point_sampling']['points_per_contact'])
            return float(np.mean(data['point_visibility'][indices] == 0))
    if touch.get("source") == "full_surface":
        with np.load(dataset.resolve_path(record["full_surface_path"]), allow_pickle=False) as data:
            return float(np.mean(data["point_visibility"] == 0))
    count = touch["contacts"]["count"]
    radius = touch["neighborhood"]["max_geodesic_distance"]
    points_per_contact = touch["point_sampling"]["points_per_contact"]
    with np.load(dataset.resolve_path(record["touch_path"]), allow_pickle=False) as data:
        count = min(count, len(data["offsets"]) - 1)
        indices = [
            selected_touch_indices(data, contact, radius, points_per_contact)
            for contact in range(count)
        ]
        visibility = data["point_visibility"][np.concatenate(indices)]
    return float(np.mean(visibility == 0))


def select_records(dataset, data_config, max_samples, seed, selection, views_per_object=1):
    from tqdm.auto import tqdm

    records_by_object = {}
    for record in dataset.records:
        records_by_object.setdefault(record["object_id"], []).append(record)

    rng = random.Random(seed)
    object_ids = sorted(records_by_object)
    rng.shuffle(object_ids)
    if max_samples:
        object_ids = object_ids[:max_samples]
    object_ids.sort()

    selected = []
    details = []
    iterator = (
        tqdm(object_ids, desc="choosing most-hidden views", unit="object")
        if selection == "hidden" else object_ids
    )
    for object_id in iterator:
        views = sorted(records_by_object[object_id], key=lambda record: record["sample_id"])
        if selection == "random":
            view_rng = random.Random(stable_seed(seed, object_id))
            first = view_rng.choice(views)
            others = [view for view in views if view is not first]
            chosen = [(None, first), *((None, view) for view in view_rng.sample(
                others, min(views_per_object - 1, len(others))))]
        else:
            scores = [(hidden_fraction(view, dataset, data_config), view) for view in views]
            chosen = sorted(scores, key=lambda item: -item[0])[:views_per_object]
        for score, record in chosen:
            selected.append(record)
            item = {
                "sample_id": record["sample_id"],
                "object_id": record["object_id"],
                "view_id": record["view_id"],
            }
            if score is not None:
                item["hidden_fraction"] = score
            details.append(item)
    return selected, details


def build_pipeline(config_path, device):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config_path = config_path.resolve()
    config = OmegaConf.load(config_path)
    OmegaConf.set_struct(config, False)
    config.workspace_dir = str(config_path.parent)
    config.device = device
    config.compile_model = False
    config.decode_formats = ["mesh"]
    config.depth_model = None
    config.slat_decoder_gs_config_path = None
    config.slat_decoder_gs_ckpt_path = None
    config.slat_decoder_gs_4_config_path = None
    config.slat_decoder_gs_4_ckpt_path = None
    pipeline = instantiate(config)
    pipeline.ss_generator = pipeline.models["ss_generator"]
    pipeline.ss_condition_embedder = pipeline.condition_embedders["ss_condition_embedder"]
    pipeline.backbone = pipeline.ss_generator.reverse_fn.backbone
    pipeline.models.eval()
    for embedder in pipeline.condition_embedders.values():
        if embedder is not None:
            embedder.eval()
    return pipeline, config


def preprocess_stage2(pipeline, images):
    from sam3d_objects.pipeline.inference_pipeline import InferencePipeline

    items = [
        InferencePipeline.preprocess_image(pipeline, image.numpy(), pipeline.slat_preprocessor)
        for image in images
    ]
    return {key: torch.cat([item[key] for item in items]) for key in items[0]}


def sample_stage1(pipeline, condition_args, condition_kwargs, touch_tokens, inference_steps, device):
    generator = pipeline.ss_generator
    previous_steps = generator.inference_steps
    generator.inference_steps = inference_steps
    latent_shapes = {
        name: (1, mapping.pos_emb.shape[0], mapping.input_layer.in_features)
        for name, mapping in pipeline.backbone.latent_mapping.items()
    }
    condition_kwargs = dict(condition_kwargs)
    if touch_tokens is not None:
        condition_kwargs["touch_tokens"] = touch_tokens
    try:
        result = generator(latent_shapes, device, *condition_args, **condition_kwargs)
    finally:
        generator.inference_steps = previous_steps
    return result


def trimesh_from_result(result):
    import trimesh

    return trimesh.Trimesh(
        vertices=result.vertices.detach().float().cpu().numpy(),
        faces=result.faces.detach().cpu().numpy(),
        process=False,
    )


def load_target_mesh(record, dataset, output_dir, surface_points, icp_points, save_points, seed):
    import trimesh

    object_id = record["object_id"]
    mesh, dataset_transform = load_dataset_mesh(record, dataset)
    object_mesh = mesh
    mesh, normalization = normalize_mesh(mesh)

    target_dir = output_dir / "targets" / safe_name(object_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = target_dir / "mesh_normalized.ply"
    if not mesh_path.exists() or mesh_path.stat().st_size == 0:
        mesh.export(mesh_path)
    icp_points_array, _ = sample_surface(mesh, icp_points, seed + 1)
    points, normals = sample_surface(mesh, surface_points, seed + 2)
    saved = min(save_points, len(points))
    points_path = target_dir / "points.npz"
    if not points_path.exists() or points_path.stat().st_size == 0:
        np.savez_compressed(
            points_path,
            points=points[:saved],
            normals=normals[:saved],
            dataset_transform=dataset_transform,
            evaluation_normalization=normalization,
            icp_seed=np.int64(seed + 1),
            surface_seed=np.int64(seed + 2),
        )
    return {
        "mesh": mesh,
        "object_mesh": object_mesh,
        "icp_points": icp_points_array,
        "points": points,
        "normals": normals,
        "mesh_path": mesh_path,
        "points_path": points_path,
    }


def save_stage1_artifact(output_dir, condition, sample_id, prediction, predicted_voxels,
                         target_voxels, coords_original, coords, downsample_factor,
                         touch_centers, joint_input=None):
    artifact_dir = output_dir / "artifacts" / safe_name(condition) / safe_name(sample_id)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stage1_path = artifact_dir / "stage1.npz"
    factor = downsample_factor.item() if torch.is_tensor(downsample_factor) else downsample_factor
    np.savez_compressed(
        stage1_path,
        latent=prediction.detach().float().cpu().numpy(),
        prediction=predicted_voxels.cpu().numpy(),
        target=target_voxels.cpu().numpy(),
        coords_original=coords_original.cpu().numpy(),
        coords=coords.cpu().numpy(),
        downsample_factor=np.asarray(factor),
        touch_centers=touch_centers,
        **(joint_input or {}),
    )
    return stage1_path


def save_generated_artifacts(output_dir, condition, sample_id, prediction, predicted_voxels,
                             target_voxels, coords_original, coords, downsample_factor, slat,
                             aligned_mesh, normalization, alignment,
                             icp_error, icp_fitness, icp_inlier_rmse, points, normals,
                             touch_centers, seed, save_points, joint_input=None):
    stage1_path = save_stage1_artifact(
        output_dir, condition, sample_id, prediction, predicted_voxels, target_voxels,
        coords_original, coords, downsample_factor, touch_centers, joint_input,
    )
    artifact_dir = stage1_path.parent
    slat_path = artifact_dir / "slat.npz"
    aligned_path = artifact_dir / "mesh_aligned.ply"
    alignment_path = artifact_dir / "alignment.npz"
    np.savez_compressed(
        slat_path,
        coords=slat.coords.detach().cpu().numpy(),
        feats=slat.feats.detach().float().cpu().numpy(),
    )
    aligned_mesh.export(aligned_path)
    np.savez_compressed(
        alignment_path,
        prediction_normalization=normalization,
        icp_transform=alignment,
        icp_error=np.float64(icp_error),
        icp_fitness=np.float64(icp_fitness),
        icp_inlier_rmse=np.float64(icp_inlier_rmse),
        points=points[:save_points],
        normals=normals[:save_points],
        stage1_seed=np.int64(seed),
        stage2_seed=np.int64(seed + 1_000_000),
        icp_seed=np.int64(seed + 1),
        surface_seed=np.int64(seed + 2),
    )
    return stage1_path, slat_path, aligned_path, alignment_path


def aligned_stage1_points(row, output_dir):
    with np.load(output_dir / row["stage1_path"], allow_pickle=False) as data:
        factor = int(data["downsample_factor"])
        if factor == 1:
            grid = data["prediction"]
            points = np.argwhere(grid).astype(np.float64) / np.asarray(grid.shape) - 0.5
        else:
            points = data["coords"][:, 1:].astype(np.float64) / 64 - 0.5
    with np.load(output_dir / row["alignment_path"], allow_pickle=False) as data:
        transform = data["icp_transform"] @ data["prediction_normalization"]
    import trimesh

    return trimesh.transform_points(points, transform), factor


def add_stage1_metrics(rows, output_dir, workers):
    by_sample = {}
    for row in rows:
        by_sample.setdefault(row["sample_id"], {})[row["condition"]] = row

    for conditions in by_sample.values():
        keys = ("stage1_aligned_chamfer", "stage1_aligned_voxel_iou_64", "stage1_downsample_factor")
        pending = [row for row in conditions.values()
                   if not all(row.get(key) not in (None, "") and np.isfinite(float(row[key])) for key in keys)]
        if not pending:
            continue
        ground_truth = conditions.get("decoded_gt")
        if ground_truth is None or not artifacts_complete(ground_truth, output_dir):
            for row in pending:
                for key in keys:
                    if row.get(key) in (None, ""):
                        row[key] = np.nan
            continue
        target_points, _ = aligned_stage1_points(ground_truth, output_dir)
        target_voxels = voxelize_points(target_points)
        for row in pending:
            if not artifacts_complete(row, output_dir):
                row["stage1_aligned_chamfer"] = np.nan
                row["stage1_aligned_voxel_iou_64"] = np.nan
                row["stage1_downsample_factor"] = np.nan
                continue
            points, factor = aligned_stage1_points(row, output_dir)
            prediction_voxels = voxelize_points(points)
            intersection = np.logical_and(prediction_voxels, target_voxels).sum()
            union = np.logical_or(prediction_voxels, target_voxels).sum()
            row["stage1_aligned_chamfer"] = symmetric_distance(points, target_points, workers)
            row["stage1_aligned_voxel_iou_64"] = float(intersection / max(union, 1))
            row["stage1_downsample_factor"] = factor


def relative(path, root):
    return str(path.relative_to(root))


def load_metrics(path):
    if not path.exists():
        return []
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def append_metric(path, row):
    write_header = not path.exists() or path.stat().st_size == 0
    fields = list(row)
    if not write_header:
        with open(path, newline="") as file:
            fields = next(csv.reader(file))
        if set(row) - set(fields):
            write_metrics(path, [*load_metrics(path), row])
            return
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, restval="nan")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_metrics(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", newline="") as file:
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(file, fieldnames=fields, restval="nan")
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def merged_metrics(sources, output_dir, stage1_only=False):
    complete = lambda row: artifacts_complete(row, output_dir, stage1_only)  # noqa: E731
    rows = {}
    for source in sources:
        for row in load_metrics(source):
            key = (row["condition"], row["sample_id"])
            # An interrupted retry/shard must not displace an intact success.
            if key not in rows or complete(row) or not complete(rows[key]):
                # Old shards can survive a restart with a different GPU count.
                # Do not let one erase derived metrics computed by the new owner.
                if key in rows and complete(rows[key]) and complete(row):
                    for metric in ("stage1_aligned_chamfer", "stage1_aligned_voxel_iou_64", "stage1_downsample_factor"):
                        previous = rows[key].get(metric)
                        current = row.get(metric)
                        if previous not in (None, "") and np.isfinite(float(previous)) and (
                            current in (None, "") or not np.isfinite(float(current))
                        ):
                            row[metric] = previous
                rows[key] = row
    return rows


def unscored_row(name, sample_id, record, dataset, output_dir, target, stage1_path, error):
    """A metrics row without Stage-2 results: a failed sample, or every sample with --stage1-only."""
    return {
        "condition": name,
        "sample_id": sample_id,
        "object_id": record["object_id"],
        "view_id": record["view_id"],
        "image_path": str(dataset.resolve_path(record["image_path"])),
        "stage1_path": relative(stage1_path, output_dir) if stage1_path is not None else "",
        "slat_path": "",
        "mesh_aligned_path": "",
        "alignment_path": "",
        "target_mesh_path": relative(target["mesh_path"], output_dir) if target else "",
        "target_points_path": relative(target["points_path"], output_dir) if target else "",
        "fscore_0.01": np.nan,
        "f_precision_0.01": np.nan,
        "f_recall_0.01": np.nan,
        "voxel_iou_64": np.nan,
        "chamfer": np.nan,
        "normal_consistency": np.nan,
        "emd": np.nan,
        "icp_error": np.nan,
        "icp_fitness": np.nan,
        "icp_inlier_rmse": np.nan,
        "error": error,
    }


def evaluate_condition(name, pipeline, encoder, loader, records, target_cache,
                       completed, metrics_path, args, joint_pointmap=False,
                       oracle_point_frame=False, use_gt_latent=False, touch_token_fn=None,
                       shared_pointmap_normalization=False, fixed_joint_patches=False, use_hand=False):
    from train import prepare_batch
    from sam3d_objects.pipeline.inference_utils import downsample_sparse_structure, prune_sparse_structure
    from evaluation.pose_metrics import save_pose, score_pose

    rows = []
    dtype = pipeline.shape_model_dtype
    remaining = sum(
        (name, record["sample_id"]) not in completed for record in loader.dataset.records
    )
    print(
        f"evaluating {name}: {remaining} new, "
        f"{len(loader.dataset) - remaining} already complete",
        flush=True,
    )

    with torch.inference_mode():
        progress = 0
        start = time.monotonic()
        for batch in loader:
            sample_id = batch["sample_id"][0]
            key = (name, sample_id)
            if key in completed:
                continue
            record = records[sample_id]
            seed = stable_seed(args.seed, sample_id)
            stage1_payload = None
            pose_fields = {
                "pose_path": "", "pose_error": "",
                "pose_box_iou_3d": np.nan, "pose_add_s": np.nan, "pose_icp_rot_deg": np.nan,
                "pose_head_rotation_deg": np.nan, "pose_head_translation_error": np.nan,
                "pose_head_scale_rel_error": np.nan,
            }
            pose_path = None
            try:
                touch_xyz = touch_mask = hand_xyz = hand_mask = None
                if not use_gt_latent:
                    prepared = prepare_batch(
                        pipeline, batch, torch.device(args.device),
                        "fp32" if args.no_amp else "bf16", encoder is not None,
                        joint_pointmap, oracle_point_frame,
                        shared_pointmap_normalization,
                        use_normals=bool(encoder is not None and getattr(encoder, "requires_normals", False)),
                        return_inputs=True,
                        fixed_joint_patches=fixed_joint_patches,
                        use_hand=use_hand,
                    )
                    _, condition_args, condition_kwargs, touch_xyz, touch_mask = prepared[:5]
                    inputs = prepared[-1]
                    if use_hand:
                        hand_xyz, hand_mask = prepared[5:7]
                stage2_inputs = None if args.stage1_only else preprocess_stage2(pipeline, batch["image"])
                torch.manual_seed(seed)
                with torch.autocast(
                    device_type=torch.device(args.device).type,
                    dtype=dtype,
                    enabled=not args.no_amp and torch.device(args.device).type == "cuda",
                ):
                    if touch_token_fn is not None:  # the trained model: touch tokens, then hand tokens
                        touch_tokens = (touch_token_fn(touch_xyz, touch_mask, hand_xyz, hand_mask)
                                        if touch_xyz is not None or hand_xyz is not None else None)
                    else:
                        touch_tokens = encoder(touch_xyz, touch_mask) if touch_xyz is not None else None
                    outputs = None if use_gt_latent else sample_stage1(
                        pipeline, condition_args, condition_kwargs, touch_tokens,
                        args.inference_steps, args.device,
                    )
                    prediction = batch["target_shape"].to(args.device) if use_gt_latent else outputs["shape"]
                    predicted_voxels = decode_voxels(pipeline.models["ss_decoder"], prediction)
                    target_voxels = decode_voxels(
                        pipeline.models["ss_decoder"], batch["target_shape"].to(args.device)
                    )

                touch_centers = (
                    touch_xyz[0, touch_mask[0], :3].cpu().numpy()
                    if touch_xyz is not None else np.empty((0, 3), dtype=np.float32)
                )
                joint_input = None
                if joint_pointmap and touch_xyz is not None:
                    from evaluation.input_visualizations import joint_camera_points
                    camera_points = joint_camera_points(touch_xyz[0, touch_mask[0], :3], inputs,
                                                        pipeline.ss_preprocessor)
                    source_indices = np.arange(int(batch['touch_mask'][0].sum()))
                    if fixed_joint_patches and 'touch_patch_count' in batch:
                        from data_generation.general.sample_touch_patches import joint_touch_indices as touch_indices
                        source_indices = touch_indices(int(batch['touch_patch_count'][0]))
                    elif fixed_joint_patches and 'joint_xyz' in batch:
                        source_indices = np.arange(7168) % len(source_indices)
                    touch_count = len(source_indices)
                    if not np.allclose(camera_points[-touch_count:],
                                       batch['touch_xyz'][0, batch['touch_mask'][0]].numpy()[source_indices],
                                       atol=1e-5, rtol=1e-5):
                        raise ValueError('Joint visualization does not round-trip to camera-space touch points')
                    joint_input = dict(encoder_input_camera=camera_points, touch_count=np.int64(touch_count),
                                       touch_source_indices=source_indices)

                coords_original = torch.argwhere(predicted_voxels).int()
                coords = coords_original
                if pipeline.downsample_ss_dist > 0:
                    coords = prune_sparse_structure(coords, pipeline.downsample_ss_dist)
                coords, downsample_factor = downsample_sparse_structure(coords)
                stage1_payload = (prediction, predicted_voxels[0], target_voxels[0],
                                  coords_original, coords, downsample_factor, touch_centers, joint_input)

                if args.stage1_only:
                    stage1_path = save_stage1_artifact(args.output_dir, name, sample_id, *stage1_payload)
                    row = unscored_row(name, sample_id, record, loader.dataset, args.output_dir,
                                       target_cache.get(record["object_id"]), stage1_path, "")
                else:
                    if not use_gt_latent:
                        pose_path = args.output_dir / "artifacts" / safe_name(name) / safe_name(sample_id) / "pose.npz"
                        try:
                            save_pose(pose_path, pipeline, outputs, inputs, downsample_factor,
                                      loader.dataset.resolve_path(record["camera_path"]),
                                      target_path=(loader.dataset.resolve_path(record["target_path"])
                                                   if loader.dataset.target_frame == "camera" else None))
                        except Exception as error:
                            pose_fields["pose_error"] = f"{type(error).__name__}: {error}"
                        if pose_path.is_file():
                            pose_fields["pose_path"] = relative(pose_path, args.output_dir)

                    torch.manual_seed(seed + 1_000_000)
                    slat = pipeline.sample_slat(
                        stage2_inputs, coords,
                        inference_steps=args.stage2_inference_steps,
                        use_distillation=False,
                    )
                    result = pipeline.decode_slat(slat, ["mesh"])["mesh"][0]
                    if not result.success:
                        raise RuntimeError("Stage-2 mesh decoder returned an empty mesh")

                    raw_mesh = trimesh_from_result(result)
                    normalized_mesh, normalization = normalize_mesh(raw_mesh)
                    prediction_icp_points, _ = sample_surface(normalized_mesh, args.icp_points, seed + 1)
                    target = target_cache[record["object_id"]]
                    aligned_mesh, alignment, icp_error, icp_fitness, icp_inlier_rmse = align_mesh(
                        normalized_mesh, target["mesh"], prediction_icp_points,
                        target["icp_points"], args.metric_workers,
                    )
                    points, normals = sample_surface(aligned_mesh, args.surface_points, seed + 2)
                    metrics = mesh_metrics(
                        points, normals, target["points"], target["normals"],
                        args.emd_points, args.device, args.metric_workers,
                    )

                    if not use_gt_latent and not pose_fields["pose_error"]:
                        try:
                            pose_fields.update(score_pose(
                                raw_mesh, target["object_mesh"], pose_path,
                                args.surface_points, args.icp_points, seed,
                            ))
                        except Exception as error:
                            pose_fields["pose_error"] = f"{type(error).__name__}: {error}"

                    paths = save_generated_artifacts(
                        args.output_dir, name, sample_id, prediction, predicted_voxels[0],
                        target_voxels[0], coords_original, coords, downsample_factor, slat,
                        aligned_mesh, normalization, alignment,
                        icp_error, icp_fitness, icp_inlier_rmse, points, normals,
                        touch_centers, seed, args.save_points, joint_input=joint_input,
                    )
                    stage1_path, slat_path, aligned_path, alignment_path = paths
                    row = {
                        "condition": name,
                        "sample_id": sample_id,
                        "object_id": record["object_id"],
                        "view_id": record["view_id"],
                        "image_path": str(loader.dataset.resolve_path(record["image_path"])),
                        "stage1_path": relative(stage1_path, args.output_dir),
                        "slat_path": relative(slat_path, args.output_dir),
                        "mesh_aligned_path": relative(aligned_path, args.output_dir),
                        "alignment_path": relative(alignment_path, args.output_dir),
                        "target_mesh_path": relative(target["mesh_path"], args.output_dir),
                        "target_points_path": relative(target["points_path"], args.output_dir),
                        **metrics,
                        "icp_error": icp_error,
                        "icp_fitness": icp_fitness,
                        "icp_inlier_rmse": icp_inlier_rmse,
                        "error": "",
                    }
            except Exception as error:
                # Reuse the normal artifact writer so successful Stage 1 remains
                # measurable even if Stage 2 or mesh scoring fails.
                failed_stage1 = (save_stage1_artifact(args.output_dir, name, sample_id, *stage1_payload)
                                 if stage1_payload is not None else None)
                row = unscored_row(name, sample_id, record, loader.dataset, args.output_dir,
                                   target_cache.get(record["object_id"]), failed_stage1,
                                   f"{type(error).__name__}: {error}")
                print(f"{name}: {sample_id} failed: {row['error']}", flush=True)
            row.update(pose_fields)
            if pose_fields.get("pose_error"):
                print(f"{name}: {sample_id} pose scoring failed: {pose_fields['pose_error']}", flush=True)
            rows.append(row)
            append_metric(metrics_path, row)
            if not row["error"]:
                completed.add(key)
            progress += 1
            elapsed = time.monotonic() - start
            eta = elapsed / progress * (remaining - progress)
            print(f"{name}: {progress}/{remaining} new samples, {elapsed / progress:.1f} s/sample, "
                  f"elapsed {timedelta(seconds=round(elapsed))}, ETA {timedelta(seconds=round(eta))}", flush=True)
    return rows


def summarize(rows, primary_conditions, diagnostic_conditions, no_touch, best_touch):
    metrics = [
        "fscore_0.01", "f_precision_0.01", "f_recall_0.01", "voxel_iou_64",
        "chamfer", "normal_consistency", "emd", "icp_error", "icp_fitness",
        "icp_inlier_rmse", "stage1_aligned_chamfer", "stage1_aligned_voxel_iou_64",
    ]
    higher_is_better = {
        "fscore_0.01", "f_precision_0.01", "f_recall_0.01", "voxel_iou_64",
        "normal_consistency", "icp_fitness", "stage1_aligned_voxel_iou_64",
    }
    if any("pose_error" in row for row in rows):
        metrics.extend(("pose_box_iou_3d", "pose_add_s", "pose_icp_rot_deg"))
        metrics.extend(("pose_head_rotation_deg", "pose_head_translation_error", "pose_head_scale_rel_error"))
        higher_is_better.add("pose_box_iou_3d")
    no_touch_runs = [no_touch] if isinstance(no_touch, str) else (no_touch or [])
    summary = {
        "primary_metric": "fscore_0.01",
        "primary_conditions": primary_conditions,
        "diagnostic_conditions": diagnostic_conditions,
        "no_touch": no_touch_runs[0] if len(no_touch_runs) == 1 else None,
        "no_touch_conditions": no_touch_runs,
        "best_touch": best_touch,
        "conditions": {},
        "comparisons": {},
    }
    by_condition = {}
    for row in rows:
        by_condition.setdefault(row["condition"], {})[row["sample_id"]] = row

    for condition in primary_conditions + diagnostic_conditions:
        samples = by_condition.setdefault(condition, {})
        summary["conditions"][condition] = {
            "completed": sum(not row["error"] for row in samples.values()),
            "failed": sum(bool(row["error"]) for row in samples.values()),
        }
        if any("pose_error" in row for row in samples.values()):
            summary["conditions"][condition]["pose_failed"] = sum(bool(row.get("pose_error")) for row in samples.values())
            summary["conditions"][condition]["pose_completed"] = sum(
                1 for row in samples.values() if not row["error"] and not row.get("pose_error")
                and np.isfinite(float(row.get("pose_add_s", np.nan)))
            )
        for metric in metrics:
            values = np.asarray([row.get(metric, np.nan) for row in samples.values() if not row["error"]], dtype=float)
            values = values[np.isfinite(values)]
            summary["conditions"][condition][metric] = {
                "mean": float(values.mean()) if len(values) else None,
                "median": float(np.median(values)) if len(values) else None,
            }

    baselines = (["official"] if "official" in by_condition else []) + [name for name in no_touch_runs if name in by_condition]
    for condition in primary_conditions + diagnostic_conditions:
        for baseline in baselines:
            if condition == baseline:
                continue
            common = sorted(set(by_condition[condition]) & set(by_condition[baseline]))
            comparison = {}
            for metric in metrics:
                pairs = [
                    (float(by_condition[condition][sample].get(metric, np.nan)), float(by_condition[baseline][sample].get(metric, np.nan)))
                    for sample in common
                    if not by_condition[condition][sample]["error"] and not by_condition[baseline][sample]["error"]
                ]
                pairs = [(value, base) for value, base in pairs if np.isfinite(value) and np.isfinite(base)]
                if not pairs:
                    continue
                sign = 1 if metric in higher_is_better else -1
                improvements = np.asarray([sign * (value - base) for value, base in pairs])
                comparison[metric] = {
                    "paired_samples": len(pairs),
                    "mean_improvement": float(improvements.mean()),
                    "median_improvement": float(np.median(improvements)),
                    "improved_fraction": float(np.mean(improvements > 0)),
                }
            summary["comparisons"][f"{condition}_vs_{baseline}"] = comparison
    return summary


def artifacts_complete(row, output_dir, stage1_only=False):
    if row.get("error") != "":
        return False
    keys = ("stage1_path", "slat_path", "mesh_aligned_path", "alignment_path", "target_mesh_path", "target_points_path")
    if "pose_error" in row and row["condition"] != "decoded_gt" and not row["pose_error"]:
        keys += ("pose_path",)
    if stage1_only:
        keys = ("stage1_path",)
    return all(row.get(key) and (output_dir / row[key]).is_file()
               and (output_dir / row[key]).stat().st_size > 0 for key in keys)


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def register_runs(output_dir, protocol, checkpoints, describe, previous_config, base_data):
    """Validate the fixed protocol and return stable names plus cumulative metadata.

    Call on rank zero only. Legacy entries whose source files changed keep their
    original names/results but are never associated with the replacement weights.
    """
    path = output_dir / "evaluation_settings.json"
    original = path.read_text() if path.exists() else None
    old = json.loads(original) if original else None
    entries = {}
    if old:
        version = old.get("format_version")
        if version not in (1, 2):
            raise ValueError(f"Unsupported evaluation settings version: {version}")
        old_protocol = {key: value for key, value in old.items() if key not in (
            "format_version", "checkpoints", "run_configs", "entries", "base_data",
        )}
        if isinstance(old_protocol.get("pose_metrics"), dict) and old_protocol["pose_metrics"].get("version") == 1:
            old_protocol["pose_metrics"] = True
        # Version 1 only adds pose-head columns; completed legacy rows keep them missing.
        if "pose_head_metrics_version" not in old_protocol and protocol.get("pose_head_metrics_version") == 1:
            old_protocol["pose_head_metrics_version"] = 1
        if old_protocol != protocol:
            changed = sorted(key for key in set(protocol) | set(old_protocol)
                             if protocol.get(key) != old_protocol.get(key))
            raise ValueError(f"Evaluation protocol changed ({', '.join(changed)}). "
                             "Use a new --output-dir to avoid mixing results.")
        if version == 2:
            entries = dict(old["entries"])
            base_data = old["base_data"]
        else:
            for checkpoint, config in zip(old["checkpoints"], old["run_configs"]):
                name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(checkpoint["path"]).parent.name)
                metadata = previous_config.get("runs", {}).get(name)
                unchanged = all(Path(item["path"]).is_file()
                                and file_identity(item["path"]) == item
                                for item in (checkpoint, config))
                entries[name] = {
                    "checkpoint_sha256": file_digest(checkpoint["path"]) if unchanged else None,
                    "config_sha256": file_digest(config["path"]) if unchanged else None,
                    "metadata": metadata or (describe(Path(checkpoint["path"])) if unchanged else None),
                    "legacy_identity": checkpoint,
                }
            # Official/decoded-GT must keep the data used in the old evaluation.
            first_metadata = next(iter(entries.values()), {}).get("metadata")
            if "data_config" in previous_config:
                base_data = previous_config["data_config"]
            elif first_metadata:
                base_data = first_metadata["data"]
            else:
                raise ValueError("Existing evaluation is missing its saved base data configuration; "
                                 "use a new --output-dir rather than guessing reference inputs.")
    elif any(output_dir.glob("metrics*.csv")):
        raise ValueError("Existing results have no resume settings. Use a new --output-dir; "
                         "old results remain available for viewing.")

    names = []
    for checkpoint in checkpoints:
        digest = file_digest(checkpoint)
        config_digest = file_digest(checkpoint.parent / "config.yaml")
        name = next((name for name, entry in entries.items()
                     if entry["checkpoint_sha256"] == digest
                     and entry["config_sha256"] == config_digest), None)
        metadata = describe(checkpoint)
        if name is not None:
            previous_data = (entries[name].get("metadata") or {}).get("data")
            if previous_data != metadata["data"]:
                raise ValueError(f"Data configuration changed for {name}. "
                                 "Use a new --output-dir to avoid reusing incompatible results.")
        if name is None:
            base = re.sub(r"[^A-Za-z0-9_.-]+", "_", checkpoint.parent.name)
            name = base
            if name in entries or name in ("official", "decoded_gt"):
                suffix = hashlib.sha256((digest + config_digest).encode()).hexdigest()[:12]
                name = f"{base}_step{metadata['step']}_{suffix}"
                if name in entries:
                    raise ValueError(f"Checkpoint condition name collision: {name}")
            entries[name] = {"checkpoint_sha256": digest, "config_sha256": config_digest,
                             "metadata": metadata}
        names.append(name)

    # Only write after every input has been validated. Preserve original v1 settings.
    if old and old.get("format_version") == 1:
        backup = path.with_name("evaluation_settings.v1.json")
        if not backup.exists():
            backup.write_text(original)
    settings = dict(protocol, format_version=2, entries=entries, base_data=base_data)
    if settings != old:
        write_json(path, settings)
    return names, settings


def validate_resume(args, checkpoints, selection_data, selected, previous_config, base_data):
    from train import checkpoint_train_scope

    settings = {key: getattr(args, key) for key in (
        "split", "selection", "max_samples", "selection_seed", "seed", "inference_steps",
        "stage2_inference_steps", "surface_points", "icp_points", "emd_points", "save_points", "no_amp",
    )}
    settings["pose_metrics"] = True
    if args.views_per_object != 1:
        settings["views_per_object"] = args.views_per_object
    if args.stage1_only:
        settings["stage1_only"] = True
    settings["pose_head_metrics_version"] = 1
    settings["data_override"] = file_identity(args.data_config) if args.data_config else None
    settings["pipeline"] = file_identity(args.pipeline_config)
    settings["selection_data"] = selection_data
    dataset = selection_data["dataset"]
    settings["dataset_files"] = [file_identity(Path(dataset["root"]) / dataset[key])
                                 for key in ("manifest", "split_file") if dataset.get(key)]
    settings["samples"] = [record["sample_id"] for record in selected]

    def describe(path):
        checkpoint, _, data = read_run(path, run_data_config(args, path), args.split)
        data = override_data_root(data, getattr(args, "data_root", None))
        return {
            "checkpoint": str(path),
            "step": checkpoint["step"],
            "conditioning_config": checkpoint.get("conditioning_config", {"no_pointmap": False, "oracle_point_frame": False}),
            "touch_config": checkpoint["touch_config"],
            "mode": checkpoint["mode"],
            "cross_attention_scope": checkpoint.get("cross_attention_scope", "kv"),
            "train_scope": checkpoint_train_scope(checkpoint),
            "pose_training_config": checkpoint.get("pose_training_config"),
            "data": data,
        }

    return register_runs(args.output_dir, settings, checkpoints, describe, previous_config, base_data)


def main():
    args = parse_args()
    from omegaconf import OmegaConf
    from dataloader import build_dataloader, load_data_config
    from train import checkpoint_train_scope, configure_encoder_data

    checkpoints = args.checkpoints or [directory / "best.pt" for directory in args.run_dirs]
    if (min(args.surface_points, args.icp_points, args.save_points, args.views_per_object) < 1
            or args.emd_points < 0 or args.max_samples < 0):
        raise ValueError("Invalid sample counts")
    if args.batch_size != 1:
        raise ValueError("Full Stage-2 mesh evaluation currently requires --batch-size 1")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    rank = 0
    if distributed:
        if not torch.cuda.is_available():
            raise ValueError("Distributed evaluation requires CUDA")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
        # Independent samples can take very different times before the final merge.
        torch.distributed.init_process_group(backend="nccl", timeout=timedelta(hours=12))
        rank = torch.distributed.get_rank()
    if args.metric_workers <= 0:
        cpu_count = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
        args.metric_workers = max(1, cpu_count // world_size)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    previous_config_path = args.output_dir / "config.json"
    if previous_config_path.exists():
        previous_config = json.loads(previous_config_path.read_text())
    else:
        previous_config_path = args.output_dir / "config.yaml"
        previous_config = yaml.safe_load(previous_config_path.read_text()) if previous_config_path.exists() else {}
    settings_path = args.output_dir / "evaluation_settings.json"
    previous_settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    with open(checkpoints[0].parent / "config.yaml") as file:
        first_run_data = yaml.safe_load(file)["data"]
    data_config = load_data_config(args.data_config) if args.data_config else first_run_data
    data_config = override_data_root(data_config, getattr(args, "data_root", None))
    data_config["dataset"]["split"] = args.split
    selection_data = (
        load_data_config(args.selection_data_config) if args.selection_data_config
        else previous_settings.get("selection_data", data_config)
    )
    selection_data = override_data_root(selection_data, getattr(args, "data_root", None))
    selection_data["dataset"]["split"] = args.split
    loader = build_dataloader(selection_data, 1, args.workers, shuffle=False, include_touch=False)
    selection_path = args.output_dir / "selected_samples.json"
    available_objects = len({record["object_id"] for record in loader.dataset.records})
    selected_objects = (
        min(args.max_samples, available_objects) if args.max_samples else available_objects
    )
    view_selection = (f"up to {args.views_per_object} " if args.views_per_object > 1 else "one ") + (
        "random view(s)" if args.selection == "random" else "most-hidden view(s)")
    print(
        f"uniformly selecting {selected_objects} of {available_objects} objects and "
        f"{view_selection} per object with seed {args.selection_seed}", flush=True,
    )
    selected, selection_details = select_records(
        loader.dataset, selection_data, args.max_samples, args.selection_seed, args.selection,
        args.views_per_object,
    )
    if not selected:
        raise ValueError("No samples selected")
    # Hash/register once, then share names and errors so no rank waits at a barrier
    # after another rank rejects incompatible inputs.
    registration = [None]
    if rank == 0:
        try:
            registration[0] = {"result": validate_resume(
                args, checkpoints, selection_data, selected, previous_config, data_config
            )}
        except Exception as error:
            registration[0] = {"error": f"{type(error).__name__}: {error}"}
    if distributed:
        torch.distributed.broadcast_object_list(registration, src=0)
    if "error" in registration[0]:
        raise ValueError(registration[0]["error"])
    names, settings = registration[0]["result"]
    data_config = settings["base_data"]
    requested = dict(zip(names, checkpoints))
    run_settings = {name: entry["metadata"] for name, entry in settings["entries"].items()
                    if entry.get("metadata") is not None}
    if rank == 0:
        views_dir = args.output_dir / "selected_views"
        for record, details in zip(selected, selection_details):
            source = loader.dataset.resolve_path(record["image_path"])
            if args.stage1_only:  # no copies: point at the dataset image
                details["image_path"] = str(source)
                continue
            views_dir.mkdir(parents=True, exist_ok=True)
            destination = views_dir / f"{safe_name(record['sample_id'])}{source.suffix}"
            if not destination.exists():
                shutil.copy2(source, destination)
            details["image_path"] = str(destination.relative_to(args.output_dir))
        write_json(selection_path, selection_details)

    all_sample_ids = [record["sample_id"] for record in selected]
    local_sample_ids = all_sample_ids[rank::world_size]
    selected = selected[rank::world_size]
    loader.dataset.records = selected
    if rank == 0:
        print(
            f"selected {len(all_sample_ids)} views across {world_size} GPU(s)",
            flush=True,
        )
        for index, item in enumerate(selection_details, 1):
            hidden = f" hidden {item['hidden_fraction']:.4f}" if "hidden_fraction" in item else ""
            print(
                f"selected {index}/{len(selection_details)}: {item['sample_id']} "
                f"object {item['object_id']} view {item['view_id']}{hidden}",
                flush=True,
            )
    print(f"rank {rank}: {len(local_sample_ids)} samples", flush=True)

    metrics_path = args.output_dir / "metrics.csv"
    rank_metrics_path = (
        args.output_dir / f"metrics_rank{rank}.tmp.csv" if distributed else metrics_path
    )
    metric_sources = [metrics_path, *sorted(args.output_dir.glob("metrics_rank*.csv"))]
    rows_by_key = merged_metrics(metric_sources, args.output_dir, args.stage1_only)
    completed = {key for key, row in rows_by_key.items()
                 if artifacts_complete(row, args.output_dir, args.stage1_only)}
    if rows_by_key:
        print(f"resume: found {len(completed)} completed evaluations", flush=True)
    if distributed:
        # Finish reading old rank files before any rank starts writing new results.
        torch.distributed.barrier()

    primary_conditions = list(dict.fromkeys(
        ["official", "decoded_gt", *settings["entries"],
         *(row["condition"] for row in rows_by_key.values())]
    ))
    diagnostic_conditions = []
    requested_conditions = ["official", "decoded_gt", *requested]
    pending_samples = {sample for sample in local_sample_ids
                       if any((name, sample) not in completed for name in requested_conditions)}
    target_cache = {}
    for record in selected:
        if record["sample_id"] in pending_samples and not args.stage1_only:
            target_cache[record["object_id"]] = load_target_mesh(
                record, loader.dataset, args.output_dir,
                args.surface_points, args.icp_points, args.save_points,
                stable_seed(args.seed, f"target:{record['object_id']}"),
            )

    pipeline_config_data = previous_config.get("pipeline_config")
    runs = [("official", None), *requested.items()]
    for run_index, (name, checkpoint_path) in enumerate(runs, 1):
        conditions = ["official", "decoded_gt"] if checkpoint_path is None else [name]
        if all((condition, sample) in completed for condition in conditions for sample in local_sample_ids):
            print(f"{name}: all local samples already complete; skipping pipeline", flush=True)
            continue
        checkpoint = None
        run_data = data_config
        conditioning = {"no_pointmap": False, "oracle_point_frame": False}
        if checkpoint_path is not None:
            checkpoint, _, run_data = read_run(checkpoint_path, run_data_config(args, checkpoint_path), args.split)
            conditioning = checkpoint.get("conditioning_config", conditioning)
        run_data = override_data_root(run_data, getattr(args, "data_root", None))
        if (checkpoint is not None and checkpoint_train_scope(checkpoint) == "shape_pose_cross_attention"
                and run_data["dataset"].get("target_frame") != "camera"):
            raise ValueError("Camera-frame pose checkpoints require camera-frame evaluation targets")
        use_touch = checkpoint is not None and checkpoint["touch_config"] is not None
        if use_touch:
            run_data = configure_encoder_data(run_data, checkpoint["touch_config"]["encoder_name"])
        shared_pointmap_normalization = conditioning.get("shared_pointmap_normalization", False)
        use_hand = checkpoint is not None and checkpoint.get("hand_config") is not None
        loader = build_dataloader(
            run_data, 1, args.workers, shuffle=False,
            include_touch=use_touch or shared_pointmap_normalization,
            oracle_point_frame=conditioning["oracle_point_frame"],
            joint_pointmap=conditioning.get('joint_pointmap_points') == 1024,
            include_hand=use_hand,
            hand_joint_frame=use_hand and checkpoint["hand_config"].get("fixed_frame_scale") is not None,
        )
        run_records = {record["sample_id"]: record for record in loader.dataset.records}
        missing = set(local_sample_ids) - run_records.keys()
        if missing:
            raise ValueError(f"Data for {name} is missing selected samples: {sorted(missing)[:10]}")
        loader.dataset.records = [run_records[sample_id] for sample_id in local_sample_ids]
        print(f"run {run_index}/{len(runs)}: loading fresh pipeline for {name}", flush=True)
        pipeline, pipeline_config = build_pipeline(args.pipeline_config, args.device)
        pipeline_config_data = OmegaConf.to_container(pipeline_config, resolve=True)
        pipeline.ss_generator.no_shortcut = True
        model = restore_run(pipeline, checkpoint, args.device) if checkpoint is not None else None
        encoder = model.touch_encoder if model is not None else None
        for condition in conditions:
            if all((condition, sample) in completed for sample in local_sample_ids):
                continue
            new_rows = evaluate_condition(
                condition, pipeline, encoder, loader, run_records, target_cache, completed,
                rank_metrics_path, args,
                joint_pointmap=checkpoint is not None and checkpoint["mode"] in ("image_touch_joint", "image_touch_hand_joint"),
                oracle_point_frame=conditioning["oracle_point_frame"],
                touch_token_fn=model.condition_tokens if model is not None else None,
                shared_pointmap_normalization=shared_pointmap_normalization,
                fixed_joint_patches=conditioning.get('joint_pointmap_points') == 1024,
                use_gt_latent=condition == "decoded_gt",
                use_hand=use_hand,
            )
            for row in new_rows:
                rows_by_key[(row["condition"], row["sample_id"])] = row
        del encoder, model, pipeline, checkpoint
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    active_conditions = set(primary_conditions + diagnostic_conditions)
    local_rows = [
        row for row in rows_by_key.values()
        if row["condition"] in active_conditions and row["sample_id"] in local_sample_ids
    ]
    if not args.stage1_only:
        add_stage1_metrics(local_rows, args.output_dir, args.metric_workers)
    write_metrics(rank_metrics_path, local_rows)

    if distributed:
        pipeline_configs = [None] * world_size
        torch.distributed.all_gather_object(pipeline_configs, pipeline_config_data)
        pipeline_config_data = next((item for item in pipeline_configs if item is not None), None)
        torch.distributed.barrier()
        if rank != 0:
            torch.distributed.destroy_process_group()
            return
        rows_by_key = merged_metrics(
            [metrics_path, *sorted(args.output_dir.glob("metrics_rank*.csv"))], args.output_dir, args.stage1_only
        )

    rows = [
        row for row in rows_by_key.values()
        if row["condition"] in active_conditions and row["sample_id"] in all_sample_ids
    ]
    write_metrics(metrics_path, rows)
    for path in args.output_dir.glob("metrics_rank*.csv"):
        path.unlink()

    means = {}
    for name, metadata in run_settings.items():
        if metadata["touch_config"] is None:
            continue
        values = [float(row["fscore_0.01"]) for row in rows
                  if row["condition"] == name and not row["error"] and np.isfinite(float(row["fscore_0.01"]))]
        if len(values) == len(all_sample_ids):
            means[name] = float(np.mean(values))
    best_touch = max(means, key=means.get) if means else None

    summary_rows = [
        row for row in rows
        if row["condition"] in active_conditions and row["sample_id"] in all_sample_ids
    ]
    no_touch = sorted(name for name, metadata in run_settings.items()
                      if metadata["touch_config"] is None)
    summary = summarize(
        summary_rows, primary_conditions, diagnostic_conditions, no_touch, best_touch
    )
    write_json(args.output_dir / "summary.json", summary)
    write_json(args.output_dir / "config.json", {
        "arguments": {
            key: [str(path) for path in value] if key in ("run_dirs", "checkpoints") and value
            else str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "selected_objects": len(all_sample_ids),
        "selection": {
            "views_per_object": args.views_per_object,
            "mode": args.selection,
            "method": "uniform objects without replacement, then " + (
                "distinct uniform views per object" if args.selection == "random"
                else "the views with the largest hidden fraction per object"
            ),
            "seed": args.selection_seed,
        },
        "mesh_protocol": {
            "normalization": "each mesh independently centered and longest bounding-box extent scaled to 2",
            "alignment": "PCA 24-orientation similarity initialization; best four refined by point-to-point ICP",
            "icp_threshold": 0.2,
            "icp_iterations": 50,
            "stage1_alignment": "each Stage-1 support uses its own Stage-2 mesh registration into the source-mesh frame",
            "stage1_downsampling": "full decoded occupancy when factor is 1; exact Stage-2 support coordinates otherwise",
            "fscore_threshold": 0.01,
            "voxel_resolution": 64,
            "voxel_iou_64": "sampled surface occupancy, not filled volume",
            "chamfer": "symmetric mean Euclidean nearest-neighbor distance",
            "emd": "entropic Sinkhorn approximation of Wasserstein-2; epsilon 0.01; 100 iterations",
            "normal_consistency": "symmetric mean absolute nearest-neighbor normal dot product",
        },
        "pipeline_config": pipeline_config_data,
        "data_config": data_config,
        "selection_data_config": selection_data,
        "runs": run_settings,
    })
    for name in ("selected_samples.yaml", "summary.yaml", "summary.tmp.yaml", "config.yaml", "config.tmp.yaml"):
        (args.output_dir / name).unlink(missing_ok=True)
    print(f"saved evaluation to {args.output_dir}")
    if distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
