"""Dataloaders for the screen: the existing TouchDataset plus whatever the conditioner loads per view."""
import json
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, RandomSampler, SequentialSampler

import train
from experiments.hand_conditioning.conditioners import Conditioner
from dataloader import build_dataloader, DistributedEvalSampler, ResumableBatchSampler, TouchDataset, collate_touch_batch


# Dexonomy's MANO hand: the saved bodies that are the 16 MANO joints (wrist, then 3 each for index, middle, pinky,
# ring, thumb), and the MANO vertex at each fingertip in the same finger order.
MANO_JOINT_BODIES = [2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22]
MANO_FINGERTIPS = [320, 443, 671, 554, 744]


def load_mano(record, root, *, articulation=False):
    """The view's 21 hand joints (16 MANO joints, then 5 fingertips) in the SAM camera frame."""
    with open(root / record["grasp_views_path"]) as file:
        view = json.load(file)["views"][record["grasp_view_index"]]
    if int(view["view"]) != int(record["view_id"]):
        raise ValueError(f"Grasp view does not match the sample: {record['sample_id']}")
    joints = np.concatenate((np.asarray(view["body_xpos"], dtype=np.float64)[MANO_JOINT_BODIES],
                             np.asarray(view["hand_vertices"], dtype=np.float64)[MANO_FINGERTIPS]))
    joints = float(view["hand_a"]) * joints + np.asarray(view["hand_b"], dtype=np.float64)  # hand -> object frame
    with np.load(root / record["camera_path"], allow_pickle=False) as camera:
        transform = np.diag([-1., -1., 1., 1.]) @ camera["T_camera_from_object"]
    joints = joints @ transform[:3, :3].T + transform[:3, 3]
    result = {"hand_joints": torch.from_numpy(joints.astype(np.float32))}
    if articulation:
        wrist = np.asarray(view["body_xmat"][MANO_JOINT_BODIES[0]]).reshape(3, 3)
        result.update(wrist_rotation=torch.tensor(transform[:3, :3] @ wrist, dtype=torch.float32),
                      grasp_type=str(view["type"]).split("_")[0], hand_object=record["object_id"])
    return result


class ConditionerDataset(Dataset):
    def __init__(self, config, conditioner_class):
        self.base = TouchDataset(config, **conditioner_class.data_options)
        self.load = conditioner_class.load  # a plain function, so workers never copy the model
        if conditioner_class.decoupled and config["dataset"]["split"] == "val":
            from functools import partial
            self.load = partial(load_mano, articulation=True)
        self.records = {record["sample_id"]: record for record in self.base.records}

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        # The base dataset can replace a view whose object mask is too small, so look the record up by id.
        sample.update(self.load(self.records[sample["sample_id"]], self.base.root))
        return sample


@contextmanager
def check_pointmap_layout(pipeline, conditioner):
    """Verify the two final streams once, before slicing the frozen fused tensor."""
    if not conditioner.needs_pointmap_tokens or hasattr(conditioner, "visual_layout"):
        yield
        return
    fuser = pipeline.ss_condition_embedder
    if fuser is None or fuser.compression_projection_multiplier > 0:
        raise ValueError("Pointmap attention requires separately concatenated visual tokens")
    encoder, streams = fuser.embedder_list[-1]
    if [tuple(pair) for pair in streams] != [("pointmap", "cropped"), ("rgb_pointmap", "full")]:
        raise ValueError(f"Expected cropped and full pointmaps last, found {streams}")
    if (encoder.input_size, encoder.patch_size) != (256, 8):
        raise ValueError("Expected 256px pointmaps with 8px patches")
    lengths = []
    hook = encoder.register_forward_hook(lambda module, args, out: lengths.append(out.shape[1]))
    try:
        yield
    finally:
        hook.remove()
    if lengths != [1024, 1024]:
        raise ValueError(f"Unexpected pointmap token lengths: {lengths}")
    conditioner.visual_layout = (sum(lengths), pipeline.backbone.cond_channels)


def prepare(pipeline, batch, conditioner, device, precision):
    """train.prepare_batch (image/pointmap tokens, targets, contact points) plus the conditioner's own input."""
    options = conditioner.data_options
    # ContactOnly reads raw points from the batch. Skip train.py's pointmap normalization.
    use_touch = options.get("include_touch", False) and not conditioner.raw_contact
    with check_pointmap_layout(pipeline, conditioner):
        targets, condition_args, condition_kwargs, touch_xyz, touch_mask, inputs = train.prepare_batch(
            pipeline, batch, device, precision, use_touch,
            joint_pointmap=options.get("joint_pointmap", False), return_inputs=True,
        )
    prepared = {
        "targets": targets, "condition_args": condition_args, "condition_kwargs": condition_kwargs,
        "touch_xyz": touch_xyz, "touch_mask": touch_mask,
        "inputs": inputs,  # preprocessed image/pointmap, with pointmap_scale and pointmap_shift
    }
    if conditioner.needs_pointmap_tokens:
        visual, = condition_args
        count, width = conditioner.visual_layout
        if visual.ndim != 3 or visual.shape[1] <= count or visual.shape[2] != width:
            raise ValueError(f"Unexpected visual context shape: {visual.shape}")
        prepared["pointmap_tokens"] = visual[:, -count:, :]
    with torch.no_grad():
        prepared["conditioner_input"] = conditioner.prepare(batch, prepared)
    return prepared


def build_loader(config, conditioner_class, batch_size, workers, shuffle, distributed):
    """Use the regular loader unless the conditioner needs extra per-view fields."""
    if conditioner_class.load is Conditioner.load:
        return build_dataloader(config, batch_size, workers, shuffle=shuffle, distributed=distributed,
                                **conditioner_class.data_options)
    dataset = ConditionerDataset(config, conditioner_class)
    seed = int(config.get("seed", 0))
    generator = torch.Generator().manual_seed(seed)
    if distributed:
        sampler = DistributedSampler(dataset, shuffle=True, seed=seed) if shuffle else DistributedEvalSampler(dataset)
    else:
        sampler = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    options = {}
    if distributed and workers > 0:
        options["multiprocessing_context"] = "spawn"
    return DataLoader(
        dataset,
        batch_sampler=ResumableBatchSampler(sampler, batch_size, drop_last=False),
        num_workers=workers,
        collate_fn=collate_touch_batch,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        **options,
    )
