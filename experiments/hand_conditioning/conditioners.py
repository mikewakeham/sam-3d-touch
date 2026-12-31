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
    decoupled = False
    gated = False
    raw_contact = False
    needs_pointmap_tokens = False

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


class DecoupledJoints(Joints):
    """Same pointmap-frame MLP, separate softmax and KV in the shape backbone."""
    decoupled = True

    def __init__(self, output_dim):
        super().__init__(output_dim, "pointmap")


class HandAttentionBlock(nn.Module):
    """Pre-norm attention updates to the joints, followed by one feed-forward update."""

    def __init__(self, dim, use_self, use_cross):
        super().__init__()
        self.self_attn = self.cross_attn = None
        if use_self:
            self.self_norm = nn.LayerNorm(dim)
            self.self_attn = nn.MultiheadAttention(dim, 16, batch_first=True)
        if use_cross:
            self.query_norm = nn.LayerNorm(dim)
            self.memory_norm = nn.LayerNorm(dim)
            self.cross_attn = nn.MultiheadAttention(dim, 16, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, hand, pointmap):
        if self.self_attn is not None:
            z = self.self_norm(hand)
            hand = hand + self.self_attn(z, z, z, need_weights=False)[0]
        if self.cross_attn is not None:
            q, kv = self.query_norm(hand), self.memory_norm(pointmap)
            hand = hand + self.cross_attn(q, kv, kv, need_weights=False)[0]
        return hand + self.ffn(hand)


class JointTransformer(Joints):
    """Keep the baseline joint tokenizer and update its 21 tokens before generation."""

    def __init__(self, output_dim, *, use_self, use_cross):
        super().__init__(output_dim, "pointmap")
        self.needs_pointmap_tokens = use_cross
        self.blocks = nn.ModuleList(HandAttentionBlock(output_dim, use_self, use_cross) for _ in range(2))
        self.output_norm = nn.LayerNorm(output_dim)

    def prepare(self, batch, prepared):
        joints = super().prepare(batch, prepared)
        if self.needs_pointmap_tokens:
            return (*joints, prepared["pointmap_tokens"])
        return joints

    def forward(self, x):
        hand = super().forward(x[:2])
        pointmap = x[2] if self.needs_pointmap_tokens else None
        for block in self.blocks:
            hand = block(hand, pointmap)
        return self.output_norm(hand)


class DecoupledSelfJoints(JointTransformer):
    """Use the self-attention encoder with separate shape-to-hand attention."""
    decoupled = True

    def __init__(self, output_dim):
        super().__init__(output_dim, use_self=True, use_cross=False)


class GatedDecoupledSelfJoints(DecoupledSelfJoints):
    """Learn a separate residual gate for each shape block."""
    gated = True


class SwiGLUDecoupledSelfJoints(DecoupledSelfJoints):
    """Project each normalized joint token once before decoupled shape attention."""

    def __init__(self, output_dim):
        super().__init__(output_dim)
        from sam3d_objects.model.layers.llama3.ff import FeedForward
        self.output_projection = FeedForward(dim=output_dim, hidden_dim=4 * output_dim, output_dim=output_dim)

    def forward(self, x):
        return self.output_projection(super().forward(x))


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
    "joints_pointmap_decoupled": DecoupledJoints,
    "joints_pointmap_self": lambda dim: JointTransformer(dim, use_self=True, use_cross=False),
    "joints_pointmap_self_decoupled": DecoupledSelfJoints,
    "joints_pointmap_self_decoupled_gated": GatedDecoupledSelfJoints,
    "joints_pointmap_self_decoupled_swiglu": SwiGLUDecoupledSelfJoints,
    "joints_pointmap_cross": lambda dim: JointTransformer(dim, use_self=False, use_cross=True),
    "joints_pointmap_both": lambda dim: JointTransformer(dim, use_self=True, use_cross=True),
    "joints_vecsetx": lambda output_dim: Joints(output_dim, "vecsetx"),
}
