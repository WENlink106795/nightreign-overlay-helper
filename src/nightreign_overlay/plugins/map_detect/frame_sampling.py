"""Fast QImage region fingerprinting, strided check-cropping, and bounded HDR normalization."""

from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import QRect
from PyQt6.QtGui import QImage

from nightreign_overlay.plugins.capture.api import crop_rgb, normalize_image

_BGRA32_FORMATS = frozenset(
    {
        QImage.Format.Format_RGB32,
        QImage.Format.Format_ARGB32,
        QImage.Format.Format_ARGB32_Premultiplied,
    }
)
_RGBA32_FORMATS = frozenset(
    {
        QImage.Format.Format_RGBA8888,
        QImage.Format.Format_RGBX8888,
    }
)
_RGB24_FORMATS = frozenset({QImage.Format.Format_RGB888})
_FINGERPRINT_GRID = 32


def _clipped_region(frame: QImage, region: QRect) -> QRect | None:
    """Translate ``region`` into ``frame`` coordinates and verify full coverage."""
    local = region.translated(-frame.offset()).intersected(frame.rect())
    if local.isEmpty() or local.width() != region.width() or local.height() != region.height():
        return None
    return local


def _raw_image_view(frame: QImage) -> tuple[np.ndarray, int] | None:
    """Return a zero-copy ``(H, bytes_per_line)`` byte view and pixel stride for common formats."""
    fmt = frame.format()
    if fmt in _BGRA32_FORMATS or fmt in _RGBA32_FORMATS:
        bpp = 4
    elif fmt in _RGB24_FORMATS:
        bpp = 3
    else:
        return None
    size_bytes = frame.sizeInBytes()
    if size_bytes <= 0:
        return None
    ptr = frame.constBits()
    ptr.setsize(size_bytes)
    rows = np.frombuffer(ptr, dtype=np.uint8).reshape(frame.height(), frame.bytesPerLine())
    return rows, bpp


def region_fingerprint(frame: QImage, region: QRect) -> bytes | None:
    """Compute a ~3-4 KB strided pixel sample of ``region`` directly from QImage memory."""
    local = _clipped_region(frame, region)
    if local is None:
        return None
    view_info = _raw_image_view(frame)
    if view_info is None:
        return None
    rows, bpp = view_info
    x, y, w, h = local.x(), local.y(), local.width(), local.height()
    step_y = max(1, h // _FINGERPRINT_GRID)
    step_x = max(1, w // _FINGERPRINT_GRID)
    pixels = rows[y : y + h : step_y, x * bpp : (x + w) * bpp].reshape(-1, w, bpp)
    # Exclude alpha/padding byte on 4-byte formats so unused alpha noise cannot break cache hits.
    return np.ascontiguousarray(pixels[:, ::step_x, :3]).tobytes()


def crop_rgb_for_check(
    frame: QImage, region: QRect, *, max_side: int = 320, downsample_above: int = 750
) -> tuple[np.ndarray | None, bool]:
    """Return ``(rgb_array, was_downsampled)`` for full-map checks with minimal memory copy."""
    local = _clipped_region(frame, region)
    if local is None:
        return None, False
    w, h = local.width(), local.height()
    # Keep <= 1080p regions (<= 750px) at native resolution; stride-sample >1080p/4K crops.
    if min(w, h) <= downsample_above:
        image = crop_rgb(frame, region)
        if image is None or image.shape[:2] != (h, w):
            return None, False
        return image, False

    view_info = _raw_image_view(frame)
    if view_info is None:
        image = crop_rgb(frame, region)
        if image is None or image.shape[:2] != (h, w):
            return None, False
        resized = cv2.resize(image, (max_side, max_side), interpolation=cv2.INTER_LINEAR)
        return resized, True

    rows, bpp = view_info
    x, y = local.x(), local.y()
    step = max(1, min(w, h) // max_side)
    fmt = frame.format()
    if bpp == 4 and frame.bytesPerLine() % 4 == 0:
        # Reading 32-bit pixels directly cuts strided copy overhead ~4x before SIMD color conversion.
        view32 = np.frombuffer(rows.data, dtype=np.uint32).reshape(frame.height(), frame.bytesPerLine() // 4)
        sampled32 = np.ascontiguousarray(view32[y : y + h : step, x : x + w : step])
        sampled = sampled32.view(np.uint8).reshape(sampled32.shape[0], sampled32.shape[1], 4)
        code = cv2.COLOR_BGRA2RGB if fmt in _BGRA32_FORMATS else cv2.COLOR_RGBA2RGB
        return cv2.cvtColor(sampled, code), True

    sampled = rows[y : y + h : step, x * bpp : (x + w) * bpp].reshape(-1, w, bpp)[:, ::step, :]
    if fmt in _BGRA32_FORMATS:
        # Windows QImage RGB32/ARGB32 stores pixels as little-endian BGRA.
        rgb = np.ascontiguousarray(sampled[:, :, 2::-1])
    elif fmt in _RGBA32_FORMATS:
        rgb = np.ascontiguousarray(sampled[:, :, :3])
    else:
        rgb = np.ascontiguousarray(sampled)
    return rgb, True


def prepare_hdr_image(image: np.ndarray, *, max_side: int) -> np.ndarray:
    """Downscale oversized captures to ``max_side`` before running LAB CLAHE normalization."""
    if min(image.shape[:2]) > max_side:
        image = cv2.resize(image, (max_side, max_side), interpolation=cv2.INTER_LINEAR)
    return normalize_image(image)
