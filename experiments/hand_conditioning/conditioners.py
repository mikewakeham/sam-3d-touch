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
    raw_contact = False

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


class ContactOnly(Contact):
    """Hand-side camera points, normalized only by VecSetX. No visible surface or pointmap frame."""
    data_options = {"include_touch": True, "joint_pointmap": False}
    raw_contact = True

    def prepare(self, batch, prepared):
        device = prepared["targets"]["shape"].device
        return tuple(batch[key].to(device, non_blocking=True) for key in ("touch_xyz", "touch_mask"))


class Joints(Conditioner):
    """21 hand-joint tokens: each joint's position in the chosen frame and its offset from the wrist.

    frame "pointmap": the pointmap's normalized frame. "vecsetx": that frame recentred and rescaled to the unit box
    of the visible object pixels, as VecSetX normalizes a cloud."""
    MIDDLE_FINGER = [0, 4, 5, 6, 17]  # wrist to middle fingertip

    @staticmethod
    def load(record, root):
        from experiments.hand_conditioning.data import load_mano
        return load_mano(record, root)

    def __init__(self, output_dim, frame, bands=9):
        super().__init__()
        from sam3d_objects.model.backbone.dit.embedder.vecsetx.utils import PointEmbed
        from sam3d_objects.model.layers.llama3.ff import FeedForward
        self.frame = frame
        self.embed = PointEmbed.embed
        self.register_buffer("basis", PointEmbed(hidden_dim=6 * bands).basis, persistent=False)
        self.mlp = FeedForward(dim=2 * (6 * bands + 3), hidden_dim=4 * output_dim, output_dim=output_dim)
        self.joint_embedding = nn.Parameter(torch.empty(1, 21, output_dim))
        nn.init.normal_(self.joint_embedding, mean=0.0, std=1.0 / output_dim**0.5)

    def prepare(self, batch, prepared):
        inputs = prepared["inputs"]
        scale, shift = (inputs[key].float().reshape(-1, 1, 3) for key in ("pointmap_scale", "pointmap_shift"))
        joints = batch["hand_joints"].to(scale.device)
        chain = joints[:, self.MIDDLE_FINGER]
        hand_length = (chain[:, 1:] - chain[:, :-1]).norm(dim=-1).sum(dim=1)
        offsets = (joints - joints[:, :1]) / hand_length[:, None, None]
        positions = (joints - shift) / scale
        if self.frame == "vecsetx":
            centre, box_scale = visible_box(inputs)
            positions = (positions - centre[:, None]) * box_scale[:, None]
        return positions, offsets

    def forward(self, x):
        positions, offsets = x
        # High-frequency phases reach hundreds of radians, beyond bf16 precision.
        with torch.autocast(positions.device.type, enabled=False):
            positions = positions.float() / 16  # as the contact encoder's placement: periods 32 to 0.125
            offsets = offsets.float()  # within one hand length: periods 2 to 1/128
            features = torch.cat((self.embed(positions, self.basis), positions,
                                  self.embed(offsets, self.basis), offsets), dim=-1)
        return self.mlp(features) + self.joint_embedding


def visible_box(inputs):
    """Centre and scale of the VecSetX unit box around each view's visible object pixels (normalized pointmap)."""
    from sam3d_objects.model.backbone.dit.embedder.touch import TouchEncoder
    pointmap = inputs["pointmap"].permute(0, 2, 3, 1).flatten(1, 2).float()
    mask = (inputs["mask"].flatten(1) > 0.5) & torch.isfinite(pointmap).all(dim=-1)
    centres, scales = [], []
    for points, valid in zip(pointmap, mask):
        points = points[valid][None]
        _, centre, scale = TouchEncoder.normalize_points_for_vecsetx(points, torch.ones_like(points[..., 0], dtype=torch.bool))
        centres.append(centre[0])
        scales.append(scale[0])
    return torch.stack(centres), torch.stack(scales)


CONDITIONERS = {
    "none": lambda output_dim: NoConditioner(),
    "contact": Contact,
    "joints_pointmap": lambda output_dim: Joints(output_dim, "pointmap"),
    "joints_vecsetx": lambda output_dim: Joints(output_dim, "vecsetx"),
}
