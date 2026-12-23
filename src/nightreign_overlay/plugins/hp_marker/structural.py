"""HP boundaries from a single horizontal RGB scanline and horizontal scale consensus."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class BoundaryEstimate:
    length: int | None
    reason: str


@dataclass(frozen=True)
class _Reference:
    scale: int
    baseline: float
    contrast: float


def estimate_boundary(image: np.ndarray) -> BoundaryEstimate:
    """Read only the center row; reject ambiguous boundaries rather than guessing.

    The crop starts at the bar's left cap. No fixed hue/palette, crop-height
    measurement, previous length, or pixels above/below the center row are used.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return BoundaryEstimate(None, "invalid_rgb_input")
    if image.shape[0] < 1 or image.shape[1] < 48:
        return BoundaryEstimate(None, "insufficient_context")
    row = image[image.shape[0] // 2]
    reference = _calibrate(row)
    if reference is None:
        return BoundaryEstimate(None, "no_coherent_start_cap")

    # Blur the extracted row horizontally: vertical padding cannot affect any scale.
    source = Image.fromarray(row[None])
    estimates = []
    for radius in (0.0, 0.6, 1.2):
        view = source.filter(ImageFilter.GaussianBlur(radius)) if radius else source
        length = _estimate_scale(np.asarray(view)[0], reference)
        if length is not None:
            estimates.append(length)
    if len(estimates) < 2:
        return BoundaryEstimate(None, "insufficient_boundary_evidence")
    if max(estimates) - min(estimates) > max(2, reference.scale * 0.2):
        return BoundaryEstimate(None, "inconsistent_scales")
    return BoundaryEstimate(int(np.median(estimates)), "scanline_consensus")


def _calibrate(row: np.ndarray) -> _Reference | None:
    gray = row.astype(np.float64).mean(axis=1)
    # A bounded prefix avoids changing the calibration when more scene is included
    # to the right. Estimate feature size from the left cap, not the crop's height.
    stop = min(64, len(row) // 3)
    body = gray[8:stop]
    baseline = float(np.median(body))
    peak = float(gray[:8].max())
    contrast = peak - baseline
    noise = float(np.median(np.abs(np.diff(body))))
    if contrast < max(8, 6 * noise):
        return None
    if np.mean(np.any(row[:stop] >= 254, axis=1)) > 0.10:
        return None
    decay = np.flatnonzero(gray[:stop] < baseline + 0.2 * contrast)
    if not len(decay):
        return None
    return _Reference(max(4, int(decay[0] * 1.5)), baseline, contrast)


@dataclass(frozen=True)
class _ScaleSignals:
    """Precomputed per-row arrays shared across all candidate peaks at one blur scale."""

    row: np.ndarray
    gray: np.ndarray
    chroma: np.ndarray
    span: int
    initial_chroma: float
    peaks: tuple[int, ...]
    right_medians: tuple[float, ...]


@dataclass(frozen=True)
class _PeakMetrics:
    """Local statistics around a single rising-edge peak."""

    x: int
    local: np.ndarray
    left_value: float
    right_value: float
    peak: float
    cap: int
    left_noise: float
    right_noise: float


def _find_peaks(gray: np.ndarray, span: int) -> list[int]:
    """Detect non-overlapping rising-edge peaks in the normalized scanline."""
    width = len(gray)
    window = max(2, round(span / 3))
    moving = np.median(sliding_window_view(gray, window), axis=1)
    rise = np.zeros(width)
    rise[window : width - window] = moving[window : width - window] - moving[: width - 2 * window]
    maxima = sliding_window_view(np.pad(rise, (window, window), constant_values=-np.inf), 2 * window + 1)
    peaks: list[int] = []
    for value in np.flatnonzero((rise > 25) & (rise >= maxima.max(axis=1))):
        x = int(value)
        if x < 3 * span or x >= width - 2 * span or (peaks and x - peaks[-1] < span):
            continue
        peaks.append(x)
    return peaks


def _measure_peak(signals: _ScaleSignals, x: int) -> _PeakMetrics:
    """Compute local luminance, noise, and cap peak coordinates around ``x``."""
    span = signals.span
    gray = signals.gray
    left = gray[x - 2 * span : x - span // 2]
    right = gray[x + span : x + 3 * span]
    left_value, right_value = float(np.median(left)), float(np.median(right))
    local = gray[x - span : x + span]
    peak = float(local.max())
    cap = x - span + int(np.argmax(local)) + 1
    left_noise = 1.4826 * float(np.median(np.abs(left - left_value)))
    right_noise = float(np.std(right))
    return _PeakMetrics(x, local, left_value, right_value, peak, cap, left_noise, right_noise)


def _empty_hp_proposal(signals: _ScaleSignals, metrics: _PeakMetrics) -> tuple[int, int] | None:
    """Propose boundary when empty HP transitions into a gray limit segment or scene."""
    span, peaks, x = signals.span, signals.peaks, metrics.x
    if metrics.right_value - metrics.left_value <= max(35, 0.4 * max(metrics.right_value, 1)):
        return None
    if metrics.left_noise >= 12 or metrics.peak < metrics.right_value - 10:
        return None
    if x == peaks[0] and any(0 < other - x < 2 * span for other in peaks):
        return None
    if metrics.left_value >= 40 and (x == peaks[0] or x - max(p for p in peaks if p < x) <= 3 * span):
        return None
    slope = np.diff(metrics.local)
    falling_cap = -slope.min() > 0.6 * slope.max()
    if metrics.peak > 1.25 * metrics.right_value and falling_cap:
        return (0, _cap_center(metrics.local, x - span))
    if (metrics.left_value < 40 or metrics.right_noise < 8) and slope.max() > 0.2 * (
        metrics.right_value - metrics.left_value
    ):
        return (0, x)
    return None


def _gray_limit_proposal(signals: _ScaleSignals, metrics: _PeakMetrics) -> tuple[int, int] | None:
    """Propose boundary for a full bar followed by a short gray limit segment and dark scene."""
    span, peaks, x = signals.span, signals.peaks, metrics.x
    if x - peaks[0] >= 2 * span or metrics.peak <= 190 or metrics.right_value <= 70:
        return None
    if any(other != x and abs(other - x) < 2 * span for other in peaks):
        return None
    following = any(
        2 * span < other - x < 8 * span and right_med < min(metrics.right_value, 60)
        for other, right_med in zip(peaks, signals.right_medians, strict=True)
    )
    if not following:
        return None
    limit_chroma = float(np.median(signals.chroma[x + span : x + 3 * span]))
    neutral_limit = signals.initial_chroma > 0 and limit_chroma < 0.1 * signals.initial_chroma
    clipped_cap = np.mean(np.all(signals.row[x - span : x + span] >= 254, axis=1)) > 0.15
    if neutral_limit and not clipped_cap:
        return (1, metrics.cap)
    return None


def _terminal_cap_proposal(signals: _ScaleSignals, metrics: _PeakMetrics) -> tuple[int, int] | None:
    """Propose boundary for a bright terminal cap followed directly by a dark, steady scene."""
    if (
        len(signals.peaks) == 1
        and metrics.left_value > metrics.right_value
        and metrics.peak > 1.8 * max(metrics.left_value, 1)
        and metrics.right_noise < 8
        and metrics.right_value < 40
    ):
        fall = metrics.x - signals.span + int(np.argmin(np.diff(metrics.local))) + 1
        return (2, fall)
    return None


def _textured_scene_proposal(signals: _ScaleSignals, metrics: _PeakMetrics) -> tuple[int, int] | None:
    """Propose boundary when a colored span after an internal division ends in a textured neutral scene."""
    span, x = signals.span, metrics.x
    if (
        x - signals.peaks[0] <= 3 * span
        or metrics.right_noise <= 30
        or metrics.peak <= 1.25 * metrics.left_value
    ):
        return None
    left_chroma = float(np.median(signals.chroma[x - 2 * span : x - span // 2]))
    if left_chroma <= 0:
        return None
    right_chroma = float(np.median(signals.chroma[x + span // 2 : x + 3 * span]))
    if right_chroma >= 0.2 * left_chroma:
        return None
    changes = -np.diff(signals.chroma[x - span : x + span])
    if changes.max() > 0.08 * left_chroma:
        return (0, x - span + int(np.argmax(changes)) + 1)
    return None


def _estimate_scale(row: np.ndarray, reference: _Reference) -> int | None:
    """Estimate HP bar length at a single horizontal Gaussian blur scale."""
    span = reference.scale
    width = len(row)
    if width < 8 * span:
        return None
    rgb = row.astype(np.float64)
    gray = (rgb.mean(axis=1) - reference.baseline) / reference.contrast * 160 + 60
    peaks = _find_peaks(gray, span)
    if not peaks:
        return None
    chroma = rgb.max(axis=1) - rgb.min(axis=1)
    # Precompute loop-invariant calibration chroma and right-hand medians once per scale.
    initial_chroma = float(np.median(chroma[8 : min(64, width // 3)]))
    right_medians = tuple(float(np.median(gray[p + span : p + 3 * span])) for p in peaks)
    signals = _ScaleSignals(row, gray, chroma, span, initial_chroma, tuple(peaks), right_medians)

    proposals: list[tuple[int, int]] = []
    for x in signals.peaks:
        metrics = _measure_peak(signals, x)
        for matcher in (
            _empty_hp_proposal,
            _gray_limit_proposal,
            _terminal_cap_proposal,
            _textured_scene_proposal,
        ):
            proposal = matcher(signals, metrics)
            if proposal is not None:
                proposals.append(proposal)
    return min(proposals)[1] if proposals else None


def _cap_center(profile: np.ndarray, start: int) -> int:
    """Interpolate a cap peak before rounding its pixel-center coordinate."""
    index = int(np.argmax(profile))
    offset = 0.0
    if 0 < index < len(profile) - 1:
        left, center, right = profile[index - 1 : index + 2]
        curvature = left - 2 * center + right
        if curvature < 0:
            offset = float(0.5 * (left - right) / curvature)
    return round(start + index + offset + 0.5)
