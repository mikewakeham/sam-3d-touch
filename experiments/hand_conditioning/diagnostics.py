"""Validation and diagnostics for the screen: per-view losses on fixed noise, shuffle check, token/attention/weight stats."""
from collections import defaultdict
from contextlib import contextmanager
from statistics import mean
import hashlib
import random

import numpy as np

import torch
import torch.distributed as dist

import train
from experiments.hand_conditioning.conditioners import Joints
from experiments.hand_conditioning.data import prepare


# Order in data.load_mano: wrist, three joints per finger, then the five fingertips.
FINGERS = ("index", "middle", "pinky", "ring", "thumb")
JOINT_NAMES = (["wrist"] + [f"{finger}_{i}" for finger in FINGERS for i in range(1, 4)]
               + [f"{finger}_tip" for finger in FINGERS])


def cross_attention_parameters(model):
    """Per block, the trained shape cross-attention weights (the attention itself and its norm)."""
    return [
        [parameter for module in (block.cross_attn["shape"], block.norm2["shape"]) for parameter in module.parameters()]
        for block in model.generator.reverse_fn.backbone.blocks
    ]


def snapshot_cross_attention(model):
    return [torch.cat([p.detach().flatten() for p in layer]).clone() for layer in cross_attention_parameters(model)]


def cross_attention_drift(model, reference):
    """How far each block's cross-attention has moved from the starting checkpoint, as a share of its starting norm."""
    drift = {}
    for index, (layer, start) in enumerate(zip(cross_attention_parameters(model), reference)):
        now = torch.cat([p.detach().flatten() for p in layer])
        drift[f"drift/layer_{index:02d}"] = ((now - start).norm() / start.norm()).item()
    drift["drift/mean"] = sum(drift.values()) / len(drift)
    return drift


def gradient_norms(model):
    return {
        "gradients/conditioner": train.gradient_norm(model.conditioner.parameters()),
        "gradients/shape_cross_attention": train.gradient_norm(
            [parameter for layer in cross_attention_parameters(model) for parameter in layer]),
    }


def fixed_noise(generator, targets, sample_ids):
    """Timestep and noise for each view, seeded by its sample id: the same in every run and on any GPU."""
    times, noise = [], {name: [] for name in targets}
    for sample_id in sample_ids:
        seed = int(hashlib.md5(sample_id.encode()).hexdigest()[:8], 16)
        rng = torch.Generator().manual_seed(seed)
        times.append(generator.training_time_sampler_fn(size=(1,), generator=rng))
        for name in sorted(targets):
            noise[name].append(torch.randn(targets[name].shape[1:], generator=rng))
    t = torch.cat(times).to(targets["shape"].device)
    return t, {name: torch.stack(values).to(targets[name]) for name, values in noise.items()}


def predict(model, x_t, t, prepared, tokens):
    """One plain flow-matching prediction of the shape latent (what training does: no shortcut step, no guidance)."""
    generator = model.generator
    kwargs = dict(prepared["condition_kwargs"])
    if tokens is not None:
        kwargs["touch_tokens"] = tokens
    output = generator.reverse_fn.backbone(
        x_t, t * generator.time_scale, *prepared["condition_args"], d=torch.zeros_like(t), **kwargs)
    return output["shape"].float()


def per_view(a, b):
    return (a - b).square().flatten(1).mean(1)


def pick_donors(objects, pool_objects):
    """For each view, the position in the pool of a view of a different object (-1 when there is none)."""
    donors = []
    for index, name in enumerate(objects):
        others = [position for position, other in enumerate(pool_objects) if other != name]
        donors.append(others[index % len(others)] if others else -1)
    return donors


def shuffle_tokens(model, inputs, tokens, previous, donors):
    """Swap normalized hand inputs before fusion. Never carry a donor's pointmap across views."""
    indices = [max(donor, 0) for donor in donors]
    if model.conditioner.needs_pointmap_tokens:
        positions, offsets, pointmap = inputs
        hand = torch.cat((positions, offsets), dim=-1)
        pool = hand if previous is None else torch.cat((hand, previous))
        pos, off = pool[indices].chunk(2, dim=-1)
        return model.tokens((pos, off, pointmap)), hand
    # With no visual fusion, swapping the encoded tokens gives the same result.
    pool = tokens if previous is None else torch.cat((tokens, previous))
    return pool[indices], tokens


def shuffle_articulation(batch, bank):
    """Swap wrist-local fingers within grasp type, preserving the recipient's wrist and hand length.

    Keep the two most recent distinct objects per type on this rank. Early views
    without a different-object match are excluded from the paired statistic.
    """
    joints = batch["hand_joints"]
    rotation = batch["wrist_rotation"]
    chain = joints[:, Joints.MIDDLE_FINGER]
    length = chain.diff(dim=1).norm(dim=-1).sum(dim=1)[:, None, None]
    local = ((joints - joints[:, :1]) @ rotation) / length
    swapped = joints.clone()
    valid = []
    for i, (category, obj) in enumerate(zip(batch["grasp_type"], batch["hand_object"])):
        pool = bank[category]
        donor = next((pool[key] for key in reversed(pool) if key != obj), None)
        if donor is not None:
            swapped[i] = joints[i, :1] + (donor @ rotation[i].T) * length[i]
            valid.append(i)
        pool.pop(obj, None)
        pool[obj] = local[i].clone()
        if len(pool) > 2:
            del pool[next(iter(pool))]
    return swapped, valid


def attention_stats(q, k, v, count, joints):
    """One sample, [1, sequence, heads, channels]. Ratios use head outputs before to_out."""
    # Chunk queries so the full [heads, shape tokens, context tokens] matrix is never retained.
    with torch.autocast(q.device.type, enabled=False):
        q, k, v = (x[0].transpose(0, 1).float() for x in (q, k, v))
        head_mass = q.new_zeros(q.size(0))
        token_mass = q.new_zeros(count)
        ratio = q.new_zeros(())
        for chunk in q.split(128, dim=1):
            logits = torch.bmm(chunk, k.transpose(1, 2))
            weights = logits.mul_(q.size(-1) ** -0.5).softmax(-1)
            extra = weights[..., -count:]
            head_mass += extra.sum((1, 2))
            if joints:
                token_mass += extra.sum((0, 1))
            part = torch.bmm(extra, v[:, -count:]).norm(dim=-1)
            total = torch.bmm(weights, v).norm(dim=-1)
            ratio += (part / total.clamp_min(1e-12)).sum()
        n = q.size(0) * q.size(1)
        return {"heads": (head_mass / q.size(1)).tolist(),
                "joints": (token_mass / n).tolist() if joints else None,
                "ratio": (ratio / n).item()}


@contextmanager
def attention_share(model, new_tokens, enabled):
    """Share of each block's shape cross-attention that lands on the last `new_tokens` tokens (first sample only).

    The backbone's attention call does not return weights, so they are recomputed here from the layer's inputs."""
    shares, handles = {}, []

    def make_hook(index):
        def hook(module, inputs):
            x, context = inputs
            x, context = x[:1], context[:1]
            q = module.to_q(x).reshape(1, x.shape[1], module.num_heads, -1)
            k, v = module.to_kv(context).reshape(1, context.shape[1], 2, module.num_heads, -1).unbind(2)
            if module.qk_rms_norm:
                q, k = module.q_rms_norm(q), module.k_rms_norm(k)
            shares[index] = attention_stats(q, k, v, new_tokens, isinstance(model.conditioner, Joints))
        return hook

    if enabled:
        for index, block in enumerate(model.generator.reverse_fn.backbone.blocks):
            handles.append(block.cross_attn["shape"].register_forward_pre_hook(make_hook(index)))
    try:
        yield shares
    finally:
        for handle in handles:
            handle.remove()


def check_visual_disabled(prepared):
    visual, = prepared["condition_args"]
    if prepared["condition_kwargs"] or torch.count_nonzero(visual).item():
        raise RuntimeError("Expected only zero visual tokens for --no-visual")


@torch.no_grad()
def validate(model, pipeline, loader, device, precision, distributed, seed, attention_batches=2, no_visual=False):
    """Match train.validate's per-rank sampling. Keep paired diagnostics on their own per-view noise."""
    conditioner = model.conditioner
    was_training = conditioner.training
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    conditioner.eval()
    try:
        with torch.random.fork_rng(devices=devices):
            rank_seed = seed + (dist.get_rank() if distributed else 0)
            random.seed(rank_seed)
            np.random.seed(rank_seed)
            torch.manual_seed(rank_seed)
            return _validate(model, pipeline, loader, device, precision, distributed, attention_batches, no_visual)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        conditioner.train(was_training)


def _validate(model, pipeline, loader, device, precision, distributed, attention_batches, no_visual):
    generator, conditioner = model.generator, model.conditioner
    total_loss, total_samples = 0.0, 0
    rows, attention = [], []
    previous, previous_objects = None, []
    articulation_bank = defaultdict(dict)
    for batch_index, batch in enumerate(loader):
        prepared = prepare(pipeline, batch, conditioner, device, precision)
        if no_visual and batch_index == 0:
            check_visual_disabled(prepared)
        targets = prepared["targets"]
        sample_ids = list(batch["sample_id"])
        objects = [sample_id.rsplit("_", 1)[0] for sample_id in sample_ids]
        with train.amp(device, precision):
            tokens = model.tokens(prepared["conditioner_input"])
            val_loss = model.loss_with_tokens(targets, prepared["condition_args"], prepared["condition_kwargs"], tokens)
        total_loss += val_loss.item() * len(sample_ids)
        total_samples += len(sample_ids)

        # Only the diagnostics below use a separate, fixed timestep and noise per sample.
        t, x0 = fixed_noise(generator, targets, sample_ids)
        x_t = generator._generate_xt(x0, targets, t)
        target = generator._generate_target(x0, targets)["shape"].float()
        visual = prepared["condition_args"][0]

        with train.amp(device, precision):
            if no_visual and batch_index == 0 and tokens is not None and not torch.isfinite(tokens).all():
                raise RuntimeError("Non-finite conditioning tokens")
            count = 0 if tokens is None else tokens.shape[1]
            # Shared attention mass is undefined when each branch has its own softmax.
            measure_share = batch_index < attention_batches and count > 0 and not conditioner.decoupled
            with attention_share(model, count, measure_share) as shares:
                prediction = predict(model, x_t, t, prepared, tokens)
            if shares:
                attention.append({**shares, "uniform": count / (count + visual.shape[1])})
            loss = per_view(prediction, target)
            batch_rows = [{"sample_id": sample_id, "t": time.item(), "loss": value.item()}
                          for sample_id, time, value in zip(sample_ids, t, loss)]

            if tokens is not None:
                if isinstance(conditioner, Joints):
                    # Zero the entire extra branch, including any pointmap features it retrieved.
                    zero_pred = predict(model, x_t, t, prepared, torch.zeros_like(tokens))
                    for row, value in zip(batch_rows, per_view(zero_pred, target).tolist()):
                        row["loss_zero_hand"] = value
                if conditioner.decoupled:
                    swapped, valid = shuffle_articulation(batch, articulation_bank)
                    if valid:
                        swapped_input = conditioner.prepare({"hand_joints": swapped}, prepared)
                        swapped_pred = predict(model, x_t, t, prepared, model.tokens(swapped_input))
                        gaps = per_view(swapped_pred, target) - loss
                        for index in valid:
                            batch_rows[index]["articulation_gap"] = gaps[index].item()
                donors = pick_donors(objects, objects + previous_objects)
                shuffled, previous = shuffle_tokens(model, prepared["conditioner_input"], tokens, previous, donors)
                shuffled_prediction = predict(model, x_t, t, prepared, shuffled)
                extra = {
                    "loss_shuffled": per_view(shuffled_prediction, target),
                    # How much the output moves when the tokens are swapped (same units as the loss).
                    "prediction_change": per_view(shuffled_prediction, prediction),
                    # 0 = this view's tokens are the same as another object's (collapsed conditioner).
                    "token_difference": (tokens.float() - shuffled.float()).flatten(1).norm(dim=1)
                                        / tokens.float().flatten(1).norm(dim=1),
                    "token_rms": tokens.float().square().mean(dim=(1, 2)).sqrt(),
                    "visual_token_rms": visual.float().square().mean(dim=(1, 2)).sqrt(),
                }
                for index, row in enumerate(batch_rows):
                    if donors[index] >= 0:
                        row.update({name: values[index].item() for name, values in extra.items()})
                previous_objects = objects
        rows.extend(batch_rows)
    total_loss, total_samples = train.aggregate(total_loss, total_samples, device, distributed)

    if distributed:
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, (rows, attention))
        rows = [row for part, _ in gathered for row in part]
        attention = [item for _, part in gathered for item in part]
    return total_loss / total_samples, rows, attention


def summarize(val_loss, rows, attention):
    """Means over the validation views; shuffle numbers only over views that had a donor."""
    metrics = {"loss/val": val_loss, "val/fixed_noise_loss": mean(row["loss"] for row in rows), "val/views": len(rows)}
    for i in range(5):
        group = [row for row in rows if min(int(row["t"] * 5), 4) == i]
        if group:
            prefix = f"val_t{i * 20}_{(i + 1) * 20}"
            metrics[f"{prefix}/views"] = len(group)
            metrics[f"{prefix}/loss"] = mean(row["loss"] for row in group)
            gaps = [row["loss_shuffled"] - row["loss"] for row in group if "loss_shuffled" in row]
            if gaps:
                metrics[f"{prefix}/shuffle_gap"] = mean(gaps)
    articulation = [row["articulation_gap"] for row in rows if "articulation_gap" in row]
    if articulation:
        metrics["val/articulation_shuffle_gap"] = mean(articulation)
        metrics["val/articulation_shuffle_views"] = len(articulation)
    zero_gaps = [row["loss_zero_hand"] - row["loss"] for row in rows if "loss_zero_hand" in row]
    if zero_gaps:
        metrics["val/zero_hand_gap"] = mean(zero_gaps)
    paired = [row for row in rows if "loss_shuffled" in row]
    if paired:
        metrics.update({
            "val/loss_shuffled": mean(row["loss_shuffled"] for row in paired),
            "val/shuffle_gap": mean(row["loss_shuffled"] - row["loss"] for row in paired),
            "val/shuffle_win_rate": mean(float(row["loss"] < row["loss_shuffled"]) for row in paired),
            "val/prediction_change": mean(row["prediction_change"] for row in paired),
            "tokens/difference_between_objects": mean(row["token_difference"] for row in paired),
            # Same names as train.py's token logging, so these share its charts.
            "tokens/surface_conditioning_rms": mean(row["token_rms"] for row in paired),
            "tokens/visual_rms": mean(row["visual_token_rms"] for row in paired),
        })
        # Cluster-robust SE of the view-weighted mean. Views of one object are correlated.
        residuals = defaultdict(float)
        for row in paired:
            obj = row["sample_id"].rsplit("_", 1)[0]
            residuals[obj] += row["loss_shuffled"] - row["loss"] - metrics["val/shuffle_gap"]
        n = len(residuals)
        if n > 1:
            metrics["val/shuffle_gap_se"] = (n / (n - 1) * sum(x*x for x in residuals.values())) ** 0.5 / len(paired)
    if attention:
        layers = sorted(key for key in attention[0] if key != "uniform")
        # Average each layer/head across sampled views before selecting the strongest head.
        heads = {layer: [mean(values) for values in zip(*(a[layer]["heads"] for a in attention))]
                 for layer in layers}
        for layer, values in heads.items():
            metrics[f"attention/layer_{layer:02d}"] = mean(values)
        metrics["attention/per_head"] = heads
        metrics["attention/max_head"] = max(max(values) for values in heads.values())
        metrics["attention/mean"] = mean(mean(values) for values in heads.values())
        metrics["attention/uniform"] = attention[0]["uniform"]
        metrics["attention/relative_to_uniform"] = metrics["attention/mean"] / metrics["attention/uniform"]
        samples = [a[layer] for a in attention for layer in layers]
        metrics["attention/value_ratio"] = mean(sample["ratio"] for sample in samples)
        if samples[0]["joints"] is not None:
            masses = [mean(values) for values in zip(*(sample["joints"] for sample in samples))]
            metrics["attention/per_joint"] = dict(zip(JOINT_NAMES, masses, strict=True))
    return metrics
