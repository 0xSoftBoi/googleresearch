"""Per-series affine pre-scaling for the forecaster (numpy, float64).

The network normalizes every series itself, but its scale floor
(``1e-3 * (1 + |mean|)`` in :mod:`timesfm3.normalization`) is absolute, so a
series in tiny units, or small moves on a large level, is flattened before the
network sees it; float32 input loses more of the same digits. The forecaster
therefore maps each series to zero mean and unit variance in float64 first and
maps the forecast back, which makes forecasts follow any change of units.
"""

from __future__ import annotations

import dataclasses

import numpy as np

#: A context whose standard deviation is at most this many units of relative
#: rounding error of its largest magnitude counts as constant.
NOISE_ULPS = 16.0

#: Detrend only if that brings the standard deviation below this fraction.
DETREND_THRESHOLD = 0.5


def as_float_array(series) -> np.ndarray:
    """A float array of ``series``; float input keeps its precision."""
    x = np.asarray(series)
    return x if x.dtype.kind == "f" else np.asarray(series, dtype=np.float64)


def mask_unrepresentable(x: np.ndarray) -> np.ndarray:
    """NaN for values beyond float32, which the network could not take as input.

    Left in, one such value (a corrupt reading, a 1.79e308 sentinel) would set
    the scale and flatten every other step.
    """
    huge = np.abs(x) > float(np.finfo(np.float32).max)
    return np.where(huge, np.nan, x) if huge.any() else x


def interpolate_gaps(x: np.ndarray) -> np.ndarray:
    """Fills non-finite runs that have an observation on both sides, linearly.

    Leading and trailing gaps stay missing: filling those is extrapolation.
    """
    seen = np.flatnonzero(np.isfinite(x))
    if len(seen) < 2:
        return x
    out = x.copy()
    inner = np.arange(seen[0], seen[-1] + 1)
    out[inner] = np.interp(inner, seen, x[seen])
    return out


@dataclasses.dataclass(frozen=True)
class SeriesScale:
    """``z = (x - center - slope * t) / scale``, t = 0 at the last context step.

    Values within ``noise`` of the line map to exactly 0.
    """

    center: float = 0.0
    scale: float = 1.0
    slope: float = 0.0
    noise: float = 0.0

    @classmethod
    def fit(cls, context: np.ndarray, detrend: bool = False) -> "SeriesScale":
        """Fits the map on the finite values of a context.

        A constant context has no spread to use as the unit. It gets
        ``1 + |mean|``, which the model's floor turns into a standard
        deviation of ``1e-3 * (1 + |mean|)``: the narrow bands around the
        level that the model gives the raw series. "Constant" means a standard
        deviation of at most ``NOISE_ULPS * eps * max|x|``, with eps that of
        the input's own float type: what remains at that size is rounding
        error, not signal. For float64 that is 3.6e-15 of the level, for
        float32 1.9e-6. Values that close to the mean, and in any case the
        whole context, are snapped to it, so the network gets exact zeros
        rather than amplified rounding error; a covariate's real jump over the
        horizon is kept.

        With ``detrend``, the least-squares line is removed as well if the
        residual's standard deviation is below ``DETREND_THRESHOLD`` of the
        original (and there are more than two points: a line fits two exactly).
        """
        seen = np.isfinite(context)
        x = context[seen].astype(np.float64)
        if not len(x):
            return cls()
        noise = NOISE_ULPS * float(np.finfo(context.dtype).eps) * float(np.abs(x).max())
        # Work on deviations from one observation, in units of the largest, so
        # a big level costs no digits and tiny or huge units cannot under- or
        # overflow when squared.
        ref = float(x[-1])
        peak = float(np.abs(x - ref).max())
        u = (x - ref) / (peak or 1.0)
        mean, std = float(u.mean()), float(u.std())
        if std * peak <= noise:
            center = ref + peak * mean
            noise = max(noise, float(np.abs(x - center).max()))
            return cls(center=center, scale=1.0 + abs(center), noise=noise)
        if detrend and len(x) > 2:
            t = (np.flatnonzero(seen) - (len(context) - 1)).astype(np.float64)
            dt = t - t.mean()
            slope = float((dt * u).sum() / (dt * dt).sum())
            residual = float((u - mean - slope * dt).std())
            if residual < DETREND_THRESHOLD * std:
                # On an exact line the residual is rounding error; keep the
                # series' own spread as the unit, so the bands stay a small
                # fraction of it.
                exact = residual * peak <= noise
                return cls(
                    center=ref + peak * (mean - slope * float(t.mean())),
                    scale=peak * (std if exact else residual),
                    slope=peak * slope,
                    noise=noise if exact else 0.0,
                )
        return cls(center=ref + peak * mean, scale=peak * std)

    def _line(self, first: int, length: int) -> np.ndarray:
        return self.center + self.slope * np.arange(first, first + length)

    def apply(self, x: np.ndarray, first: int) -> np.ndarray:
        """Scales ``x``, whose first value sits at step ``first``."""
        dev = x.astype(np.float64) - self._line(first, len(x))
        if self.noise:
            dev[np.abs(dev) <= self.noise] = 0.0
        return dev / self.scale

    def invert(self, z: np.ndarray, first: int) -> np.ndarray:
        """Maps (H,) or (H, Q) scaled values back to original units."""
        line = self._line(first, len(z))
        return z.astype(np.float64) * self.scale + line.reshape((-1,) + (1,) * (z.ndim - 1))
