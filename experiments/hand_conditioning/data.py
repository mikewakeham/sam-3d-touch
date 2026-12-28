"""Dataloaders for the screen: the existing TouchDataset plus whatever the conditioner loads per view."""
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, RandomSampler, SequentialSampler

import train
from dataloader import DistributedEvalSampler, ResumableBatchSampler, TouchDataset, collate_touch_batch


class ConditionerDataset(Dataset):
    def __init__(self, config, conditioner_class):
        self.base = TouchDataset(config, **conditioner_class.data_options)
        self.load = conditioner_class.load  # a plain function, so workers never copy the model
        self.records = {record["sample_id"]: record for record in self.base.records}

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        # The base dataset can replace a view whose object mask is too small, so look the record up by id.
        sample.update(self.load(self.records[sample["sample_id"]], self.base.root))
        return sample


def prepare(pipeline, batch, conditioner, device, precision):
    """train.prepare_batch (image/pointmap tokens, targets, contact points) plus the conditioner's own input."""
    options = conditioner.data_options
    targets, condition_args, condition_kwargs, touch_xyz, touch_mask, inputs = train.prepare_batch(
        pipeline, batch, device, precision, options.get("include_touch", False),
        joint_pointmap=options.get("joint_pointmap", False), return_inputs=True,
    )
    prepared = {
        "targets": targets, "condition_args": condition_args, "condition_kwargs": condition_kwargs,
        "touch_xyz": touch_xyz, "touch_mask": touch_mask,
        "inputs": inputs,  # preprocessed image/pointmap, with pointmap_scale and pointmap_shift
    }
    with torch.no_grad():
        prepared["conditioner_input"] = conditioner.prepare(batch, prepared)
    return prepared


def build_loader(config, conditioner_class, batch_size, workers, shuffle, distributed):
    """Same samplers as dataloader.build_dataloader: seeded shuffle for training, contiguous shards for validation."""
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
