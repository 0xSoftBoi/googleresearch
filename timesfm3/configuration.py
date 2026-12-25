"""Configuration for TimesFM-3.

The base configuration has 334M parameters, close to the 331M of the released
TimesFM-3; the layers differ (see ARCHITECTURE.md). A small configuration is
provided for local experimentation.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class TimesFM3Config:
    """Hyper-parameters of the TimesFM-3 architecture.

    Attributes:
        patch_len: Number of contiguous time steps grouped into one patch.
            TimesFM-3 uses patches of 32 time steps.
        model_dim: Transformer hidden dimension.
        num_layers: Number of alternating transformer layers. Layers with an
            even index apply causal temporal attention (across time, within a
            series); layers with an odd index apply cross-variate attention
            (across series, within a time step).
        num_heads: Attention heads for both attention types.
        ff_dim: Hidden dimension of the feed-forward blocks.
        dropout: Dropout rate (0 for inference / zero-shot use).
        lookahead_patches: For past-future ("known ahead") covariates, each
            token concatenates the current patch with this many future
            patches so the model can peek at upcoming known signals.
        quantiles: Quantile levels predicted per target and horizon step.
            Like the released model, 9 quantiles from the 10th to the 90th
            percentile. The point forecast beside them is this
            implementation's own; the released model returns the median.
        max_context_patches: Maximum number of context patches the
            forecaster feeds the model (older history is cropped). 512
            patches (16,384 steps) is this implementation's choice; the
            released forecaster keeps the last 15,360 steps.
        max_horizon_patches: Maximum number of contiguous masked patches the
            model decodes in a single forward pass. The high-level
            forecaster extends beyond this by rolling the decode forward.
            The "released" architecture never rolls: there this is only the
            longest masked block its preset is trained on.
        architecture: "alternating" (this repository's original model,
            :class:`timesfm3.model.TimesFM3Model`) or "released" (the layout
            of Google's released inference code,
            :class:`timesfm3.released.ReleasedStyleModel`). Checkpoints
            pickled before this field existed have no such attribute and
            fall back to the class default, "alternating".
    """

    patch_len: int = 32
    model_dim: int = 1280
    num_layers: int = 20
    num_heads: int = 16
    ff_dim: int = 3840
    dropout: float = 0.0
    lookahead_patches: int = 1
    quantiles: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    max_context_patches: int = 512
    max_horizon_patches: int = 8
    architecture: str = "alternating"

    @property
    def num_quantiles(self) -> int:
        return len(self.quantiles)

    @property
    def output_dim_per_step(self) -> int:
        # One point forecast plus one value per quantile level.
        return 1 + self.num_quantiles

    @property
    def max_context_len(self) -> int:
        return self.max_context_patches * self.patch_len

    @property
    def max_horizon_len(self) -> int:
        return self.max_horizon_patches * self.patch_len

    @classmethod
    def base(cls) -> "TimesFM3Config":
        """~334M parameter configuration.

        Shares the released TimesFM-3's 20 transformer layers, model
        dimension 1280, 16 attention heads and 32-step input patches. The
        released FFN is 1280 wide, not 3840, and each released layer holds
        both attentions.
        """
        return cls()

    @classmethod
    def small(cls) -> "TimesFM3Config":
        """A small configuration for demos and CPU experimentation."""
        return cls(
            model_dim=256,
            num_layers=6,
            num_heads=8,
            ff_dim=1024,
            max_context_patches=64,
        )

    @classmethod
    def tiny(cls) -> "TimesFM3Config":
        """A tiny configuration that trains in minutes on CPU."""
        return cls(
            model_dim=128,
            num_layers=4,
            num_heads=4,
            ff_dim=512,
            max_context_patches=32,
            max_horizon_patches=4,
        )

    @classmethod
    def released_base(cls) -> "TimesFM3Config":
        """The released model's own dimensions (330,710,976 parameters).

        From the ``config.json`` published with the weights: 20 layers, each
        with both attentions, model and feed-forward width 1280, 16 heads.
        Google's forecaster caps the context at 15,360 steps.
        """
        return cls(
            ff_dim=1280,
            lookahead_patches=2,
            max_context_patches=480,
            architecture="released",
        )

    @classmethod
    def released_small(cls) -> "TimesFM3Config":
        """The released layout at ~4.9M parameters, trainable on a CPU.

        Seven layers rather than six keep it near the 5.2M of ``small``: a
        layer here is lighter (10 d^2 weights against 12 d^2).
        """
        return cls(
            model_dim=256,
            num_layers=7,
            num_heads=8,
            ff_dim=256,
            lookahead_patches=2,
            max_context_patches=32,
            max_horizon_patches=8,
            architecture="released",
        )

    @classmethod
    def released_tiny(cls) -> "TimesFM3Config":
        """The released layout at test size."""
        return cls(
            model_dim=64,
            num_layers=2,
            num_heads=4,
            ff_dim=64,
            lookahead_patches=2,
            max_context_patches=32,
            max_horizon_patches=4,
            architecture="released",
        )
