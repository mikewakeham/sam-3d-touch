"""Shape cross-attention with separate softmaxes for visual and touch tokens."""
from copy import deepcopy

import torch
from torch import nn

from .full_attn import scaled_dot_product_attention
from .modules import MultiHeadAttention


class DecoupledCrossAttention(nn.Module):
    def __init__(self, source: MultiHeadAttention, *, gated=False):
        super().__init__()
        # Keep pretrained parameter names and initialize the independent touch
        # projection only after the visual checkpoint has been loaded.
        self.num_heads = source.num_heads
        self.to_q = source.to_q
        self.to_kv = source.to_kv
        self.to_out = source.to_out
        self.to_kv_touch = deepcopy(source.to_kv)
        self.touch_gate = nn.Parameter(torch.zeros((), device=source.to_kv.weight.device)) if gated else None
        self.qk_rms_norm = source.qk_rms_norm
        if self.qk_rms_norm:
            self.q_rms_norm = source.q_rms_norm
            self.k_rms_norm = source.k_rms_norm
        self.record_rms = False
        self.branch_rms = None

    def _attend(self, q, kv):
        kv = kv.reshape(*kv.shape[:2], 2, self.num_heads, -1)
        if self.qk_rms_norm:
            k, v = kv.unbind(dim=2)
            return scaled_dot_product_attention(q, self.k_rms_norm(k), v)
        return scaled_dot_product_attention(q, kv)

    def forward(self, x, context, *, touch_count=0):
        if not 0 <= touch_count < context.shape[1]:
            raise ValueError("Decoupled attention requires a nonempty visual prefix")
        split = context.shape[1] - touch_count
        q = self.to_q(x).reshape(*x.shape[:2], self.num_heads, -1)
        if self.qk_rms_norm:
            q = self.q_rms_norm(q)
        h = self._attend(q, self.to_kv(context[:, :split]))
        if touch_count:
            touch = self._attend(q, self.to_kv_touch(context[:, split:]))
            if self.touch_gate is not None:
                touch = touch * self.touch_gate.tanh().to(touch.dtype)
            if self.record_rms:
                self.branch_rms = torch.stack([
                    branch.detach().float().square().mean().sqrt() for branch in (h, touch)
                ])
            h = h + touch
        return self.to_out(h.flatten(2))
