import torch
import torch.nn as nn

from sam3d_objects.model.layers.llama3.ff import FeedForward

# Zbalpha/VecSetX in the cluster's Hugging Face cache, each at the commit that added it.
VECSETX_CHECKPOINTS = {
    "learnable": "/n/home12/mwakeham/.cache/huggingface/hub/models--Zbalpha--VecSetX/snapshots/5fb84917189d2bee8392404f833f42ca5c067e0b/learnable_vec1024x32_dim1024_depth24_sdf_nb/checkpoint-125.pth",
    "point": "/n/home12/mwakeham/.cache/huggingface/hub/models--Zbalpha--VecSetX/snapshots/3f82c587b66a45b33b257be1090ea00372ae9388/point_vec1024x32_dim1024_depth24_sdf_nb/checkpoint-110.pth",
}
PLACEMENTS = (None, "fourier", "raw", "global")


def make_vecsetx(query_type="learnable"):
    from .vecsetx import autoencoder as vecsetx
    return getattr(vecsetx, f"{query_type}_vec1024x32_dim1024_depth24_nb")()


def make_craftsman():
    from .craftsman import CraftsManEncoder
    return CraftsManEncoder()


def make_triposg():
    from .triposg import TripoSGPointEncoder
    return TripoSGPointEncoder()


ENCODERS = {
    "vecsetx": {
        "constructor": make_vecsetx,
        "repo_id": "Zbalpha/VecSetX",
        "filename": (
            "learnable_vec1024x32_dim1024_depth24_sdf_nb/"
            "checkpoint-125.pth"
        ),
    },
    "craftsman": {"constructor": make_craftsman},
    "triposg": {"constructor": make_triposg},
}

# These are the only VecSetX parameters used by encoder.encode().
VECSETX_ENCODE_PARAMETER_PREFIXES = (
    "latents.",
    "point_embed.",
    "cross_attend_blocks.",
    "bottleneck.pre_bottleneck_proj.",
)

def checkpoint_encoder_config(config, state_dict, prefix):
    """A saved encoder config without removed fields; refuses checkpoints that used a removed option."""
    if config is None:
        return None
    config = dict(config)
    # get_config saved use_position only when False; early checkpoints predate the field, so check the weights.
    used = config.pop("use_position", any(name.startswith(prefix + "position_projection.") for name in state_dict))
    config.pop("position_scale", None)
    if used:
        raise ValueError("Checkpoint uses the removed touch position embedding")
    if config.get("fixed_frame_scale") is not None:
        raise ValueError("Checkpoint uses the removed fixed-scale hand frame")
    config.pop("fixed_frame_scale", None)
    return config


class Placement(nn.Module):
    """Zero-initialized MLP from a token's pointmap-frame position to an offset added to the token.
    fourier: VecSetX PointEmbed sin/cos of position / 16 (periods 32 to 0.125) plus the position; raw: the position
    alone (Point-MAE); global: the hand's box centre with Fourier features plus its log radius, the same for all tokens."""

    def __init__(self, kind, output_dim, bands=9):
        super().__init__()
        from .vecsetx.utils import PointEmbed
        self.kind = kind
        self.embed = PointEmbed.embed
        if kind != "raw":
            self.register_buffer("basis", PointEmbed(hidden_dim=6 * bands).basis, persistent=False)
        input_dim = 3 + (0 if kind == "raw" else 6 * bands) + (kind == "global")
        self.mlp = FeedForward(dim=input_dim, hidden_dim=output_dim, output_dim=output_dim)
        nn.init.zeros_(self.mlp.w2.weight)  # ControlNet-style: starts as exactly no change

    def forward(self, positions, radius):
        # High-frequency phases reach hundreds of radians, beyond bf16 precision.
        with torch.autocast(positions.device.type, enabled=False):
            positions = positions.float()
            if self.kind == "raw":
                return self.mlp(positions)
            positions = positions / 16
            features = [self.embed(positions, self.basis), positions]
            if self.kind == "global":
                features.append(radius.float().log())
            return self.mlp(torch.cat(features, dim=-1))


class TouchEncoder(nn.Module):
    def __init__(
        self,
        encoder_name="vecsetx",
        output_dim=1024,
        trainable=False,
        use_learn=False,
        pretrained=True,
        encoder_checkpoint=None,
        query_type="learnable",
        placement=None,
    ):
        super().__init__()

        if encoder_name not in ENCODERS:
            raise ValueError(f"Unknown encoder {encoder_name!r},available encoders: {tuple(ENCODERS)}")

        config = ENCODERS[encoder_name]

        self.encoder_name = encoder_name
        self.output_dim = output_dim
        self.use_learn = bool(use_learn)
        self.pretrained = bool(pretrained)
        self.requires_normals = encoder_name != "vecsetx"
        self.encoder_checkpoint = str(encoder_checkpoint) if encoder_checkpoint is not None else None
        if not self.pretrained and (not trainable or self.use_learn):
            raise ValueError("Scratch initialization requires a trainable encoder without frozen decoder features")
        if self.requires_normals and self.use_learn:
            raise ValueError("Decoder features are only supported for VecSetX")
        if self.encoder_checkpoint and not self.pretrained:
            raise ValueError("An encoder checkpoint cannot be used with random initialization")
        if query_type not in VECSETX_CHECKPOINTS or placement not in PLACEMENTS:
            raise ValueError(f"Unknown query type {query_type!r} or placement {placement!r}")
        if (query_type == "point" or placement is not None) and (encoder_name != "vecsetx" or self.use_learn):
            raise ValueError("Point queries and placement are only supported for VecSetX encoder features")
        if placement in ("fourier", "raw") and query_type != "point":
            raise ValueError("Per-token placement needs point queries, whose seeds give each token a position")
        self.query_type = query_type
        self.encoder = make_vecsetx(query_type) if encoder_name == "vecsetx" else config["constructor"]()
        self.num_points = getattr(self.encoder, "num_inputs", None)

        if self.pretrained and self.requires_normals:
            from .surface_encoder_utils import load_surface_encoder_weights
            load_surface_encoder_weights(self.encoder, encoder_name, self.encoder_checkpoint)
        elif self.pretrained:
            checkpoint_path = self.encoder_checkpoint or VECSETX_CHECKPOINTS[query_type]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state_dict = checkpoint.get("model", checkpoint)
            self.encoder.load_state_dict(state_dict, strict=True)

        latent_dim = (self.encoder.latent_dim if self.requires_normals
                      else self.encoder.bottleneck.pre_bottleneck_proj.out_features)
        if self.use_learn:
            latent_dim = self.encoder.bottleneck.post_bottleneck_proj.out_features
        self.output_projection = nn.Sequential(
            nn.LayerNorm(latent_dim),
            FeedForward(
                dim=latent_dim,
                hidden_dim=4 * output_dim,
                output_dim=output_dim,
            ),
        )

        self.touch_embedding = nn.Parameter(torch.empty(1, 1, output_dim))
        nn.init.normal_(self.touch_embedding, mean=0.0, std=1.0 / output_dim**0.5)
        self.placement = Placement(placement, output_dim) if placement is not None else None

        self.set_trainable(trainable)

    def set_trainable(self, trainable):
        self.encoder_trainable = bool(trainable)

        self.encoder.requires_grad_(False)

        if self.encoder_trainable:
            for name, parameter in self.encoder.named_parameters():
                # These embeddings are shared by encode() and learn().
                if self.use_learn and name.startswith("latents."):
                    continue
                if self.requires_normals or name.startswith(VECSETX_ENCODE_PARAMETER_PREFIXES):
                    parameter.requires_grad_(True)
        self.encoder.train(self.training and self.encoder_trainable)

    def train(self, mode=True):
        super().train(mode)
        # Keep frozen encoders' query sampling deterministic during adapter training.
        self.encoder.train(mode and self.encoder_trainable)
        return self

    def get_trainable_parameters(self):
        return (
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def get_config(self):
        config = {
            "encoder_name": self.encoder_name,
            "output_dim": self.output_dim,
            "trainable": self.encoder_trainable,
        }
        if self.use_learn:
            config["use_learn"] = True
        if not self.pretrained:
            config["pretrained"] = False
        if self.encoder_checkpoint is not None:
            config["encoder_checkpoint"] = self.encoder_checkpoint
        if self.query_type != "learnable":
            config["query_type"] = self.query_type
        if self.placement is not None:
            config["placement"] = self.placement.kind
        return config

    def forward(self, points, point_mask=None, placement_points=None, use_placement=True):
        """placement_points: take the placement from this other cloud instead (validation checks)."""
        channels = 6 if self.requires_normals else 3
        if points.ndim != 3 or points.shape[-1] != channels:
            raise ValueError(f"Expected points shaped [B, N, {channels}], got {tuple(points.shape)}")

        if self.requires_normals:
            points, _, _ = self.prepare_surface(points, point_mask)
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.encoder_trainable):
                tokens = self.encoder.encode(points)
        elif self.query_type == "point":
            points, point_mask, shifts, scales = self.prepare_points(points, point_mask)
            seeds = self.sample_seeds(points, point_mask)
            tokens = self.encode_point_queries(points, point_mask, seeds)
        else:
            points, point_mask, shifts, scales = self.prepare_points(points, point_mask)
            tokens = self.encoder.encode(points, point_mask)["x"]
        if self.use_learn:
            tokens = self.encoder.learn(tokens)
        tokens = self.output_projection(tokens) + self.touch_embedding
        if self.placement is None or not use_placement:
            return tokens
        if placement_points is not None:
            points, point_mask, shifts, scales = self.prepare_points(placement_points)
            seeds = self.sample_seeds(points, point_mask) if self.placement.kind != "global" else None
        # Undo the VecSetX normalization: seeds (or the box centre) back in the input frame.
        if self.placement.kind == "global":
            positions = shifts[:, None]
        else:
            positions = seeds / scales[:, None] + shifts[:, None]
        return tokens + self.placement(positions, 1 / scales[:, None])

    def sample_seeds(self, points, point_mask):
        """VecSetX point queries: farthest-point seeds of the normalized cloud, random start only in training (as
        VecSetX's own subsample), and limited to each cloud's valid points."""
        from pytorch3d.ops import sample_farthest_points
        seeds, _ = sample_farthest_points(points, lengths=point_mask.sum(dim=1), K=self.encoder.num_latents,
                                          random_start_point=self.training)
        return seeds

    def encode_point_queries(self, points, point_mask, seeds):
        """VecSetX encode() for point queries, with the seeds given so their positions are known."""
        cross_attn, cross_ff = self.encoder.cross_attend_blocks
        x = self.encoder.point_embed(seeds)
        x = cross_attn(x, context=self.encoder.point_embed(points), mask=point_mask) + x
        x = cross_ff(x) + x
        return self.encoder.bottleneck.pre(x)["x"]

    def prepare_surface(self, surface, point_mask=None):
        if point_mask is not None and (point_mask.shape != surface.shape[:2] or not point_mask.all()):
            raise ValueError("CraftsMan/TripoSG require equally sized, unpadded full-surface clouds")
        if surface.shape[1] < self.encoder.num_latents or not torch.isfinite(surface).all():
            raise ValueError("Surface must be finite and contain at least as many points as encoder queries")
        points, normals = surface[..., :3], surface[..., 3:]
        if not torch.allclose(normals.norm(dim=-1), torch.ones_like(normals[..., 0]), atol=1e-4, rtol=0):
            raise ValueError("Surface normals must be unit vectors paired with the XYZ points")
        # Adapt camera-frame clouds to the [-1, 1] object cube used by the VAEs.
        # CraftsMan supplementary §1.1 / data/base.py. TripoSG exposes this domain
        # in scripts/inference_vae.py, but does not release its full training preprocessing.
        # Fit the sampled cloud, preserving aspect ratio and camera orientation.
        lower, upper = points.amin(dim=1), points.amax(dim=1)
        shifts = (lower + upper) / 2
        extent = (upper - lower).amax(dim=-1, keepdim=True)
        if (extent <= 0).any():
            raise ValueError("Surface must have a positive extent")
        scales = 2 / extent
        points = (points - shifts[:, None]) * scales[:, None]
        return torch.cat((points, normals), dim=-1), shifts, scales

    def prepare_points(self, points, point_mask=None):
        batch_size, point_count, _ = points.shape

        if point_mask is None:
            point_mask = torch.ones(batch_size, point_count, dtype=torch.bool, device=points.device)
        else:
            if point_mask.shape != points.shape[:2]:
                raise ValueError("Point mask shape does not match points")

            point_mask = point_mask.to(device=points.device,dtype=torch.bool)

        if (point_mask[:, 1:] & ~point_mask[:, :-1]).any():
            raise ValueError("point_mask must be packed to the front")

        lengths = point_mask.sum(dim=1)

        if (lengths == 0).any():
            raise ValueError("Point cloud contains no valid points")

        points, shifts, scales = self.normalize_points_for_vecsetx(points, point_mask)

        if self.num_points is None or point_count == self.num_points:
            return points, point_mask, shifts, scales

        from pytorch3d.ops import sample_farthest_points
        points, indices = sample_farthest_points(
            points,
            lengths=lengths,
            K=self.num_points,
            random_start_point=False,
        )

        return points, indices >= 0, shifts, scales

    @staticmethod
    def normalize_points_for_vecsetx(points, point_mask):
        normalized = torch.zeros_like(points)
        shifts = []
        scales = []

        for index in range(len(points)):
            surface = points[index, point_mask[index]]
            shift = (surface.max(dim=0).values + surface.min(dim=0).values) / 2
            surface = surface - shift
            distances = torch.linalg.vector_norm(surface, dim=1)
            radius = distances.max()
            if not torch.isfinite(radius) or radius <= 0:
                raise ValueError(f"Point cloud {index} must have a positive finite radius")
            scale = 1 / radius
            normalized[index, point_mask[index]] = surface * scale
            shifts.append(shift)
            scales.append(scale)

        return normalized, torch.stack(shifts), torch.stack(scales).unsqueeze(1)
