"""Request / response contracts for the forecasting API (Pydantic v2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Series(BaseModel):
    """One time series. ``null`` values are missing observations."""

    name: str | None = Field(default=None, max_length=128)
    values: list[float | None] = Field(min_length=2)

    @field_validator("values")
    @classmethod
    def _at_least_one_observation(cls, v):
        if not any(x is not None for x in v):
            raise ValueError("a series needs at least one non-null value")
        return v


class ForecastRequest(BaseModel):
    targets: list[Series] = Field(min_length=1, description="Series to forecast.")
    past_covariates: list[Series] = Field(
        default_factory=list, description="History-only features (same length as targets)."
    )
    future_covariates: list[Series] = Field(
        default_factory=list,
        description="Known-ahead features covering context + horizon steps.",
    )
    horizon: int = Field(ge=1, le=4096, description="Steps to forecast.")
    model: str | None = Field(default=None, description="Registry name; default if omitted.")
    quantiles: bool = Field(default=True, description="Include the 9 quantile paths.")
    timestamps: list[str] | None = Field(
        default=None, description="Context timestamps (ISO 8601), one per step."
    )
    freq: str | None = Field(
        default=None, description="Step size for output timestamps, e.g. '15min', '1h', 'D'."
    )


class TargetForecast(BaseModel):
    name: str
    point: list[float]
    quantiles: dict[str, list[float]] | None = None


class ForecastResponse(BaseModel):
    model: str
    horizon: int
    quantile_levels: list[float]
    timestamps: list[str] | None = None
    forecasts: list[TargetForecast]
    latency_ms: float


class BacktestRequest(BaseModel):
    """Walk-forward comparison of models on the caller's own series."""

    series: list[Series] = Field(min_length=1)
    context: int = Field(ge=8, le=16384, description="Context steps per window.")
    horizon: int = Field(ge=1, le=1024)
    models: list[str] | None = Field(default=None, description="Default: every model.")
    reference: str = Field(default="last-value", description="Model the others are tested against.")
    windows: int = Field(default=20, ge=3, le=500, description="Forecast origins per series.")
    metric: Literal["mae", "mse"] = "mae"
    overlap: bool = Field(
        default=False,
        description="Allow overlapping windows (more origins, less independence).",
    )
    past_covariates: list[Series] = Field(
        default_factory=list,
        description="History-only features, step-aligned with (and as long as) every series.",
    )
    future_covariates: list[Series] = Field(
        default_factory=list,
        description="Known-ahead features, step-aligned with every series; each window "
        "sees their realized values over context + horizon.",
    )
    ablate_covariates: bool = Field(
        default=False,
        description="Also score each covariate-capable model without covariates "
        "(reported as '<model>-nocov').",
    )


class ModelScore(BaseModel):
    model: str
    mean_loss: float
    ratio: float = Field(description="mean loss / reference mean loss; < 1 is better")
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    p_adjusted: float | None
    win_rate: float
    n: int
    n_effective: float
    verdict: str
    used_covariates: bool = False


class BacktestResponse(BaseModel):
    reference: str
    reference_loss: float
    metric: str
    context: int
    horizon: int
    windows_per_series: int
    scores: list[ModelScore]
    latency_ms: float


class VolatilityRequest(BaseModel):
    """Variance forecast + Moreira-Muir sizing from daily returns or prices."""

    returns: list[float] | None = Field(default=None, description="Daily log returns.")
    prices: list[float] | None = Field(default=None, description="Alternatively, daily prices.")
    horizon: int = Field(default=5, ge=1, le=252)
    vol_target: float = Field(default=0.10, gt=0, le=2.0, description="Annualized target vol.")
    max_leverage: float = Field(default=3.0, gt=0, le=20.0)

    @field_validator("prices")
    @classmethod
    def _positive_prices(cls, v):
        if v is not None and any(p is None or p <= 0 for p in v):
            raise ValueError("prices must be positive")
        return v


class VolatilityModelForecast(BaseModel):
    model: str
    variance_path: list[float] = Field(description="Daily variance forecast per horizon step.")
    mean_variance: float
    annualized_vol: float
    weight: float = Field(description="vol_target / forecast vol, capped at max_leverage.")


class VolatilityResponse(BaseModel):
    horizon: int
    n_returns: int
    realized_vol_annualized: float = Field(description="Trailing 21-day realized vol.")
    forecasts: list[VolatilityModelForecast]
    latency_ms: float


class ModelInfo(BaseModel):
    name: str
    kind: str
    description: str
    parameters: int
    supports_covariates: bool
    default: bool
    meta: dict


class Health(BaseModel):
    status: str
    version: str
    models: int
    default_model: str | None
    device: str


class AnomalyRequest(BaseModel):
    """Walk-forward anomaly scoring of whole series."""

    series: list[Series] = Field(min_length=1)
    model: str | None = None
    context: int = Field(default=96, ge=8, le=16384, description="History used before each block.")
    block: int = Field(default=24, ge=1, le=512, description="Steps forecast per origin.")
    threshold: float = Field(default=2.0, gt=0, description="Score above which a point is flagged (1 = 80% band edge).")
    min_band: float = Field(
        default=0.0, ge=0, allow_inf_nan=False,
        description="Least distance from the median to a band edge, in the units of the series "
        "(e.g. the sensor's resolution). 0 keeps the model's own band.",
    )
    timestamps: list[str] | None = None
    include_scores: bool = Field(default=False, description="Return the full per-step score/expected/band arrays.")


class Anomaly(BaseModel):
    index: int
    timestamp: str | None = None
    value: float
    expected: float
    lower: float
    upper: float
    score: float
    direction: Literal["high", "low"]


class SeriesAnomalies(BaseModel):
    name: str
    n_scored: int
    n_flagged: int
    anomalies: list[Anomaly]
    scores: list[float | None] | None = None
    expected: list[float | None] | None = None
    lower: list[float | None] | None = None
    upper: list[float | None] | None = None


class AnomalyResponse(BaseModel):
    model: str
    context: int
    block: int
    threshold: float
    min_band: float = 0.0
    series: list[SeriesAnomalies]
    latency_ms: float


class Usage(BaseModel):
    name: str
    plan: str
    month: str
    points_used: int
    requests: int
    monthly_quota: int | None
    points_remaining: int | None
