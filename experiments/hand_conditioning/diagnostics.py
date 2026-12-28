"""Validation and diagnostics for the screen: per-view losses on fixed noise, shuffle check, token/attention/weight stats."""
from contextlib import contextmanager
import hashlib

import torch
import torch.distributed as dist

import train
from experiments.hand_conditioning.data import prepare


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
            k = module.to_kv(context).reshape(1, context.shape[1], 2, module.num_heads, -1)[:, :, 0]
            if module.qk_rms_norm:
                q, k = module.q_rms_norm(q), module.k_rms_norm(k)
            weights = torch.einsum("blhc,bmhc->bhlm", q.float(), k.float()) / q.shape[-1] ** 0.5
            shares[index] = weights.softmax(-1)[..., -new_tokens:].sum(-1).mean().item()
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
def validate(model, pipeline, loader, device, precision, distributed, attention_batches=2, no_visual=False):
    """Returns (rows, attention): one row per view, and per-block attention shares from the first few batches.

    Each view is noised to a fixed timestep with fixed noise and predicted twice: with its own extra tokens and with
    the tokens of a view of another object (the shuffle check)."""
    generator, conditioner = model.generator, model.conditioner
    was_training = conditioner.training
    conditioner.eval()
    rows, attention = [], []
    previous_tokens, previous_objects = None, []
    for batch_index, batch in enumerate(loader):
        prepared = prepare(pipeline, batch, conditioner, device, precision)
        if no_visual and batch_index == 0:
            check_visual_disabled(prepared)
        targets = prepared["targets"]
        sample_ids = list(batch["sample_id"])
        objects = [sample_id.rsplit("_", 1)[0] for sample_id in sample_ids]
        t, x0 = fixed_noise(generator, targets, sample_ids)
        x_t = generator._generate_xt(x0, targets, t)
        target = generator._generate_target(x0, targets)["shape"].float()
        visual = prepared["condition_args"][0]

        with train.amp(device, precision):
            tokens = model.tokens(prepared["conditioner_input"])
            if no_visual and batch_index == 0 and tokens is not None and not torch.isfinite(tokens).all():
                raise RuntimeError("Non-finite conditioning tokens")
            count = 0 if tokens is None else tokens.shape[1]
            with attention_share(model, count, batch_index < attention_batches and count > 0) as shares:
                prediction = predict(model, x_t, t, prepared, tokens)
            if shares:
                attention.append({**shares, "uniform": count / (count + visual.shape[1])})
            loss = per_view(prediction, target)
            batch_rows = [{"sample_id": sample_id, "t": time.item(), "loss": value.item()}
                          for sample_id, time, value in zip(sample_ids, t, loss)]

            if tokens is not None:
                pool = tokens if previous_tokens is None else torch.cat((tokens, previous_tokens))
                donors = pick_donors(objects, objects + previous_objects)
                shuffled = pool[[max(donor, 0) for donor in donors]]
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
                previous_tokens, previous_objects = tokens, objects
        rows.extend(batch_rows)
    conditioner.train(was_training)

    if distributed:
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, (rows, attention))
        rows = [row for part, _ in gathered for row in part]
        attention = [item for _, part in gathered for item in part]
    return rows, attention


def summarize(rows, attention):
    """Means over the validation views; shuffle numbers only over views that had a donor."""
    def mean(values):
        values = list(values)
        return sum(values) / len(values)

    metrics = {"loss/val": mean(row["loss"] for row in rows), "val/views": len(rows)}
    for i in range(5):
        group = [row for row in rows if min(int(row["t"] * 5), 4) == i]
        if group:
            prefix = f"val_t{i * 20}_{(i + 1) * 20}"
            metrics[f"{prefix}/views"] = len(group)
            metrics[f"{prefix}/loss"] = mean(row["loss"] for row in group)
            gaps = [row["loss_shuffled"] - row["loss"] for row in group if "loss_shuffled" in row]
            if gaps:
                metrics[f"{prefix}/shuffle_gap"] = mean(gaps)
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
    if attention:
        layers = sorted(key for key in attention[0] if key != "uniform")
        for layer in layers:
            metrics[f"attention/layer_{layer:02d}"] = mean(item[layer] for item in attention)
        metrics["attention/mean"] = mean(metrics[f"attention/layer_{layer:02d}"] for layer in layers)
        # What the share would be if every token got equal attention.
        metrics["attention/uniform"] = attention[0]["uniform"]
    return metrics
