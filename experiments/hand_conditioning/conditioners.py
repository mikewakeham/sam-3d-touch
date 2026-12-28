"""Conditioning methods for the hand-conditioning screen: each one turns a batch into extra cross-attention tokens."""
import torch
from torch import nn


class Conditioner(nn.Module):
    """A method = what it loads, how it prepares a batch, and the encoder that makes its tokens.

    data_options: passed to TouchDataset (which existing fields it should load).
    load(record, root): extra per-view fields, read in the dataloader worker. Must not use self.
    prepare(batch, prepared): the encoder's input for this batch, on the GPU, no gradients.
    forward(x): tokens [B, N, 1024], appended after the image/pointmap tokens. None = no extra tokens.
    """
    data_options = {"include_touch": False}

    @staticmethod
    def load(record, root):
        return {}

    def prepare(self, batch, prepared):
        return None

    def forward(self, x):
        return None


class NoConditioner(Conditioner):
    """Pointmap-only continuation (the control)."""


class Contact(Conditioner):
    """The existing contact encoder on the saved joint cloud (1024 pointmap + 7168 contact points)."""
    data_options = {"include_touch": True, "joint_pointmap": True}

    def __init__(self, output_dim):
        super().__init__()
        from sam3d_objects.model.backbone.dit.embedder.touch import TouchEncoder
        self.encoder = TouchEncoder(encoder_name="vecsetx", output_dim=output_dim)

    def prepare(self, batch, prepared):
        return prepared["touch_xyz"], prepared["touch_mask"]

    def forward(self, x):
        return self.encoder(*x)


CONDITIONERS = {
    "none": lambda output_dim: NoConditioner(),
    "contact": Contact,
}
