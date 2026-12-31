"""Train for one conditioning method, starting from SAM 3D or a pointmap checkpoint."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import numpy as np
import torch
import yaml
from torch.nn.parallel import DistributedDataParallel

import train
from dataloader import load_data_config
from experiments.hand_conditioning import diagnostics
from experiments.hand_conditioning.conditioners import (
    CONDITIONERS, ContactOnly, Joints, JointTransformer, SwiGLUDecoupledSelfJoints,
)
from experiments.hand_conditioning.data import MANO_FINGERTIPS, MANO_JOINT_BODIES, build_loader, prepare


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditioner", choices=sorted(CONDITIONERS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Optional pointmap checkpoint over pretrained SAM 3D")
    parser.add_argument("--no-visual", action="store_true", help="Zero visual tokens and omit visible points from contact")
    parser.add_argument("--data-config", type=Path, default="configs/objaverse_oa_mano_v1/data_contact_hand.yaml")
    parser.add_argument("--pipeline-config", type=Path, default="checkpoints/hf/pipeline.yaml")
    parser.add_argument("--resume", action="store_true", help="Continue from last.pt in the output folder")
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--val-every", type=int, default=2500)
    parser.add_argument("--val-at-start", action="store_true", help="Also validate before the first optimizer step")
    parser.add_argument("--val-views-per-object", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4, help="Per GPU")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--cross-attention-learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--token-scale", type=float, default=1.0,
                        help="Fixed multiplier on the conditioner's tokens (4.7 starts contact tokens at the visual tokens' size)")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", -1)))
    args = parser.parse_args()
    # Same trained weights as the mano_v1 runs: the shape cross-attention and its norm in every block.
    args.train_scope, args.cross_attention_scope = "shape_cross_attention", "full"
    if getattr(CONDITIONERS[args.conditioner], "decoupled", False) and (
            args.no_visual or args.cross_attention_learning_rate <= 0):
        parser.error("Decoupled joints require visual tokens and trainable shape cross-attention")
    return args


class Model(torch.nn.Module):
    """Named like train.TouchTrainingModel (`generator.`) so the pointmap checkpoint's weight names match."""

    def __init__(self, generator, conditioner, token_scale=1.0):
        super().__init__()
        self.generator = generator
        self.conditioner = conditioner
        self.token_scale = token_scale
        if conditioner.decoupled:
            from sam3d_objects.model.backbone.tdfy_dit.modules.attention.decoupled_attention import (
                DecoupledCrossAttention,
            )
            for block in generator.reverse_fn.backbone.blocks:
                source = block.cross_attn["shape"]
                block.cross_attn["shape"] = DecoupledCrossAttention(
                    source, gated=conditioner.gated
                ).train(source.training)

    def tokens(self, conditioner_input):
        tokens = self.conditioner(conditioner_input)
        return tokens if tokens is None else self.token_scale * tokens

    def forward(self, targets, condition_args, condition_kwargs, conditioner_input):
        return self.loss_with_tokens(targets, condition_args, condition_kwargs, self.tokens(conditioner_input))

    def loss_with_tokens(self, targets, condition_args, condition_kwargs, tokens):
        kwargs = dict(condition_kwargs)
        if tokens is not None:
            kwargs["touch_tokens"] = tokens
        return self.generator.loss(targets, *condition_args, **kwargs)[0]


def load_init(model, path):
    """Load visual weights, leaving the hand encoder and optional gates freshly initialized."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    unknown = [name for name in state if name not in parameters]
    if unknown:
        raise ValueError(f"{len(unknown)} checkpoint weights are not trained in this run, e.g. {unknown[:3]}. "
                         "--init must be a pointmap-only run with the same training scope.")
    wrong_shape = [name for name in state if state[name].shape != parameters[name].shape]
    if wrong_shape:
        raise ValueError(f"Checkpoint weight shapes differ, e.g. {wrong_shape[:3]}")
    # A pointmap-only checkpoint updates visual KV after the wrapper's initial copy.
    if model.conditioner.decoupled:
        for name in parameters:
            if ".to_kv_touch." in name:
                visual = name.replace(".to_kv_touch.", ".to_kv.")
                if name in state or visual not in state:
                    raise ValueError("--init requires a pointmap-only checkpoint with visual KV weights")
                state[name] = state[visual]
    fresh = [name for name in parameters if name not in state]
    outside = [name for name in fresh if not name.startswith("conditioner.")
               and not (model.conditioner.gated and name.endswith(".cross_attn.shape.touch_gate"))]
    if outside:
        raise ValueError(f"{len(outside)} trained weights outside the conditioner are missing from the checkpoint, "
                         f"e.g. {outside[:3]}")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name]))
    return len(state), len(fresh), checkpoint["step"]


def describe_conditioner(args, conditioner, width):
    """Save the reconstruction recipe alongside the trainable weights, including non-parameter choices."""
    config = dict(version=1, name=args.conditioner, output_dim=width, token_scale=args.token_scale,
                  no_visual=args.no_visual, data_options=conditioner.data_options)
    if conditioner.decoupled:
        config["touch_fusion"] = "decoupled"
    if conditioner.gated:
        config["touch_gate"] = dict(activation="tanh", init=0.0, per_layer=True)
    if isinstance(conditioner, SwiGLUDecoupledSelfJoints):
        config["output_projection"] = dict(activation="SwiGLU", hidden_dim=conditioner.output_projection.w1.out_features)
    if isinstance(conditioner, Joints):
        config.update(frame=conditioner.frame, bands=conditioner.basis.shape[1] // 3,
                      bodies=MANO_JOINT_BODIES, fingertips=MANO_FINGERTIPS,
                      position_divisor=16, hand_length_chain=conditioner.MIDDLE_FINGER)
    if isinstance(conditioner, JointTransformer):
        block = conditioner.blocks[0]
        config.update(depth=len(conditioner.blocks), self_attention=block.self_attn is not None,
                      pointmap_attention=block.cross_attn is not None,
                      heads=(block.self_attn or block.cross_attn).num_heads,
                      ffn_width=block.ffn[1].out_features, activation="GELU", pre_norm=True,
                      output_norm="LayerNorm",
                      pointmap_streams=["pointmap", "rgb_pointmap"] if conditioner.needs_pointmap_tokens else [])
    return config


def save_checkpoint(path, state):
    """Keep the previous checkpoint usable if a write fails."""
    tmp = path.with_suffix(".pt.tmp")
    try:
        torch.save(state, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    args = parse_args()
    last_path = args.output_dir / "last.pt"
    if args.resume and not last_path.is_file():
        raise FileNotFoundError(last_path)
    if not args.resume and (args.output_dir / "config.yaml").exists():
        raise FileExistsError(f"Run already exists: {args.output_dir} (use --resume to continue it)")

    distributed, rank, world_size, device = train.setup_distributed(args)
    main_process = rank == 0
    torch.set_float32_matmul_precision("high")
    from loguru import logger
    if not main_process:
        logger.remove()

    data_config = load_data_config(args.data_config)
    seed = int(data_config.get("seed", 0))
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    pipeline = train.build_stage1_pipeline(args.pipeline_config, device, no_visual=args.no_visual)
    factory = ContactOnly if args.no_visual and args.conditioner == "contact" else CONDITIONERS[args.conditioner]
    conditioner = factory(pipeline.backbone.cond_channels).to(device)
    if args.no_visual and conditioner.needs_pointmap_tokens:
        raise ValueError(f"{args.conditioner} requires visual pointmap tokens, remove --no-visual")
    model = Model(pipeline.ss_generator, conditioner, args.token_scale)
    conditioner_config = describe_conditioner(args, conditioner, pipeline.backbone.cond_channels)

    train_loader = build_loader(data_config, type(conditioner), args.batch_size, args.workers,
                                shuffle=True, distributed=distributed)
    val_config = copy.deepcopy(data_config)
    val_config["dataset"]["split"] = "val"
    val_config["dataset"]["max_views_per_object"] = args.val_views_per_object
    val_loader = build_loader(val_config, type(conditioner), args.batch_size, args.val_workers,
                              shuffle=False, distributed=distributed)

    # Cross-attention group from the trainer (it also sets which backbone weights train), then the conditioner's own.
    optimizer, parameters = train.build_optimizer(None, pipeline.backbone, args)
    conditioner_parameters = [parameter for parameter in conditioner.parameters() if parameter.requires_grad]
    if conditioner_parameters:
        optimizer.add_param_group({"params": conditioner_parameters, "lr": args.learning_rate, "name": "conditioner"})
        parameters = parameters + conditioner_parameters

    step_offset = 0
    if args.init is not None:
        loaded, fresh, step_offset = load_init(model, args.init)
    reference = diagnostics.snapshot_cross_attention(model) if main_process else None
    step, wandb_id, best_loss = 0, None, float("inf")
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        if checkpoint.get("conditioner_config", conditioner_config) != conditioner_config:
            raise ValueError("Checkpoint conditioner configuration differs from this run")
        best_loss = checkpoint.get("best_loss", float("inf"))
        train.load_trainable_state_dict(model, checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, wandb_id = checkpoint["step"], checkpoint["wandb_id"]
        del checkpoint

    raw_model = model
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)

    run = None
    if main_process:
        import wandb
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "world_size": world_size,
            "global_batch_size": args.batch_size * world_size,
            "data": data_config,
            "conditioner_config": conditioner_config,
            "validation": {"loss": "generator.loss", "seed": seed + 1, "data": val_config},
        }
        if not args.resume:
            with open(args.output_dir / "config.yaml", "w") as file:
                yaml.safe_dump(config, file, sort_keys=False)
        run = wandb.init(project="sam-3d-touch", name=args.output_dir.name, dir=str(args.output_dir), config=config,
                         id=wandb_id, resume="must" if wandb_id else None)
        run.define_metric("global_step")
        run.define_metric("*", step_metric="global_step")
        print(f"conditioner: {args.conditioner}")
        print(f"trainable conditioner parameters: {sum(p.numel() for p in conditioner_parameters):,}")
        if args.init is None:
            print("initialized from pretrained SAM 3D")
        else:
            print(f"initialized from {args.init} (step {step_offset}): {loaded} weights from the checkpoint, "
                  f"{fresh} freshly initialized weights")
        print(f"visual tokens disabled: {args.no_visual}, conditioner class: {type(conditioner).__name__}")
        print(f"train views: {len(train_loader.dataset)}; val views: {len(val_loader.dataset)}; "
              f"global batch size: {args.batch_size * world_size}")
        if args.resume:
            print(f"resumed at step {step}")

    def log(metrics):
        # global_step continues from the init checkpoint so charts line up with it; step counts this run only.
        metrics = {"global_step": step + step_offset, "step": step, **metrics}
        if conditioner.gated and "loss/train" in metrics:
            gates = torch.stack([block.cross_attn["shape"].touch_gate.detach() for block in pipeline.backbone.blocks])
            metrics["gates/abs_per_layer"] = gates.tanh().abs().tolist()
        with open(args.output_dir / "metrics.jsonl", "a") as file:
            file.write(json.dumps(metrics) + "\n")
        # Keep the full diagnostic record local and publish only the dashboard metrics.
        dashboard = {key: metrics[key] for key in (
            "global_step", "loss/train", "loss/val", "performance/samples_per_second",
            "gradients/conditioner", "gradients/shape_cross_attention", "attention/mean",
            "tokens/surface_conditioning_rms", "tokens/visual_rms",
        ) if key in metrics}
        if "val/shuffle_gap" in metrics:
            dashboard["conditioning/shuffle_gap"] = metrics["val/shuffle_gap"]
        run.log(dashboard)

    def validate():
        start = time.perf_counter()
        val_loss, rows, attention = diagnostics.validate(
            raw_model, pipeline, val_loader, device, args.precision, distributed, seed=seed + 1, no_visual=args.no_visual)
        if not main_process:
            return val_loss
        with open(args.output_dir / "val_per_view.jsonl", "a") as file:
            for row in rows:
                view = {key: value for key, value in row.items() if key != "articulation_gap"}
                file.write(json.dumps({"step": step, **view}) + "\n")
        metrics = diagnostics.summarize(val_loss, rows, attention)
        metrics.update(diagnostics.cross_attention_drift(raw_model, reference))
        metrics["val/seconds"] = time.perf_counter() - start
        log(metrics)
        gap = f" shuffle_gap {metrics['val/shuffle_gap']:.6f}" if "val/shuffle_gap" in metrics else ""
        print(f"step {step}/{args.max_steps} val_loss {metrics['loss/val']:.6f}{gap} "
              f"({metrics['val/seconds']:.0f} s)", flush=True)

        return val_loss

    def validate_and_save():
        nonlocal best_loss
        val_loss = validate()
        improved = val_loss < best_loss
        best_loss = min(best_loss, val_loss)
        if main_process:
            epoch_index, batch_index = divmod(step, len(train_loader))
            state = {
                "model": train.trainable_state_dict(raw_model),
                "optimizer": optimizer.state_dict(),
                "step": step, "global_step": step + step_offset,
                "epoch": epoch_index, "batch_in_epoch": batch_index,
                "best_loss": best_loss, "val_loss": val_loss,
                "wandb_id": run.id,
                "mode": "hand_conditioning",
                "train_scope": args.train_scope,
                "cross_attention_scope": args.cross_attention_scope,
                "conditioner_config": conditioner_config,
                "run_config": config,
            }
            save_checkpoint(last_path, state)
            if improved:
                save_checkpoint(args.output_dir / "best.pt", state)
        if distributed:
            torch.distributed.barrier()

    if args.val_at_start and step == 0:
        validate_and_save()

    conditioner.train()
    epoch, start_batch = divmod(step, len(train_loader))
    log_start = time.perf_counter()
    total_loss, total_samples = 0.0, 0
    while step < args.max_steps:
        if distributed:
            train_loader.batch_sampler.sampler.set_epoch(epoch)
        train_loader.batch_sampler.start_batch = start_batch
        for batch_index, batch in enumerate(train_loader, start=start_batch):
            prepared = prepare(pipeline, batch, conditioner, device, args.precision)
            if main_process and step == 0 and conditioner.needs_pointmap_tokens:
                print(f"pointmap context: {tuple(prepared['pointmap_tokens'].shape)}")
            if args.no_visual and batch_index == start_batch:
                diagnostics.check_visual_disabled(prepared)
            optimizer.zero_grad(set_to_none=True)
            with train.amp(device, args.precision):
                loss = model(prepared["targets"], prepared["condition_args"], prepared["condition_kwargs"],
                             prepared["conditioner_input"])
            loss.backward()
            step += 1
            batch_size = batch["target_shape"].shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            should_log = step == 1 or step % args.log_every == 0
            gradients = diagnostics.gradient_norms(raw_model) if should_log and main_process else {}
            if args.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(parameters, args.gradient_clip)
            optimizer.step()

            if should_log:
                loss_sum, samples = train.aggregate(total_loss, total_samples, device, distributed)
                total_loss, total_samples = 0.0, 0
            if should_log and main_process:
                seconds = time.perf_counter() - log_start
                log_start = time.perf_counter()
                mean_loss = loss_sum / samples
                log({"loss/train": mean_loss, "performance/samples_per_second": samples / seconds, **gradients})
                print(f"step {step}/{args.max_steps} loss {mean_loss:.6f} "
                      f"throughput {samples / seconds:.2f} samples/s", flush=True)
            if step % args.val_every == 0 or step == args.max_steps:
                validate_and_save()
                log_start = time.perf_counter()
            if step >= args.max_steps:
                break
        epoch, start_batch = epoch + 1, 0

    if main_process:
        run.finish()


if __name__ == "__main__":
    main()
