"""Port of the legacy DAY I/II/III white-mask template matcher."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QRect
from PyQt6.QtGui import QImage

from nightreign_overlay.core.images import read_cv2_image
from nightreign_overlay.plugins.capture.api import crop_rgb, hdr_to_sdr, resize_to_height

LANGUAGES = ("chs", "cht", "eng", "jp")
TEMPLATE_HEIGHT = 30
_MASK_LOWER_WHITE = np.array([0, 0, 200])
_MASK_UPPER_WHITE = np.array([179, 90, 255])
_SCALES = np.linspace(0.8, 1.2, 20)


@dataclass(frozen=True)
class DayDetectResult:
    day: int | None
    scores: tuple[float, float, float]
    seconds: float


@dataclass(frozen=True)
class _DayTemplates:
    scaled_masks: tuple[tuple[np.ndarray, ...], ...]
    # DAY II/III labels are wider than DAY I; their regions grow around the calibrated DAY I centre.
    width_ratios: tuple[float, ...]


class DayDetector:
    def __init__(self, template_dir: Path) -> None:
        self._template_dir = template_dir
        self._language: str | None = None
        self._templates: _DayTemplates | None = None
        self._last_key: tuple[QRect, str, bool] | None = None
        self._last_crop: np.ndarray | None = None
        self._last_scores: tuple[float, float, float] | None = None

    def _templates_for(self, language: str) -> _DayTemplates | None:
        if language not in LANGUAGES:
            return None
        if language == self._language:
            return self._templates

        # Cache failed loads too: a missing resource should not trigger disk reads on every frame.
        self._language, self._templates = language, None
        self._last_key = self._last_crop = self._last_scores = None
        masks = []
        for day in range(1, 4):
            try:
                image = read_cv2_image(self._template_dir / f"{language}_{day}.png")
            except OSError:
                return None
            masks.append(
                _white_mask(cv2.cvtColor(resize_to_height(image, TEMPLATE_HEIGHT), cv2.COLOR_BGR2RGB))
            )

        width = masks[0].shape[1]
        self._templates = _DayTemplates(
            tuple(_scale_mask(mask) for mask in masks), tuple(mask.shape[1] / width for mask in masks)
        )
        return self._templates

    def available(self, language: str) -> bool:
        return self._templates_for(language) is not None

    def detect(
        self, frame: QImage, region: QRect, language: str, threshold: float, *, hdr: bool = False
    ) -> DayDetectResult | None:
        if not region.isValid():
            return None
        templates = self._templates_for(language)
        if templates is None:
            return None
        started = time.perf_counter()
        center_x = region.x() + region.width() // 2
        day_regions = tuple(
            QRect(
                center_x - int(region.width() * ratio) // 2,
                region.y(),
                int(region.width() * ratio),
                region.height(),
            )
            for ratio in templates.width_ratios
        )
        widest_left = min(rect.x() for rect in day_regions)
        widest_right = max(rect.x() + rect.width() for rect in day_regions)
        widest_region = QRect(widest_left, region.y(), widest_right - widest_left, region.height())
        frame_bounds = frame.rect().translated(frame.offset())

        if frame_bounds.contains(widest_region):
            scores = self._detect_unified(frame, region, widest_region, day_regions, templates, language, hdr)
        else:
            self._last_key = self._last_crop = self._last_scores = None
            scores = self._detect_clipped(frame, day_regions, templates, hdr)

        # Legacy order: the first day under the threshold wins.
        day = next((index for index, score in enumerate(scores, 1) if score < threshold), None)
        return DayDetectResult(day, scores, time.perf_counter() - started)

    def _detect_unified(
        self,
        frame: QImage,
        region: QRect,
        widest_region: QRect,
        day_regions: tuple[QRect, ...],
        templates: _DayTemplates,
        language: str,
        hdr: bool,
    ) -> tuple[float, float, float]:
        """Crop the widest DAY union once, reuse cached scores on static ROIs, and slice sub-crops."""
        widest = crop_rgb(frame, widest_region)
        if widest is None:
            self._last_key = self._last_crop = self._last_scores = None
            return (float("inf"), float("inf"), float("inf"))
        cache_key = (QRect(region), language, hdr)
        if (
            cache_key == self._last_key
            and self._last_crop is not None
            and self._last_scores is not None
            and np.array_equal(widest, self._last_crop)
        ):
            return self._last_scores

        self._last_key = cache_key
        self._last_crop = widest.copy()
        processed = hdr_to_sdr(widest) if hdr else widest
        no_white_possible = processed.shape[0] > TEMPLATE_HEIGHT and int(processed.max()) < 200
        scores: list[float] = []
        for scaled_masks, day_region in zip(templates.scaled_masks, day_regions, strict=True):
            if day_region.isEmpty():
                scores.append(float("inf"))
                continue
            if no_white_possible:
                resized_width = max(1, int(day_region.width() * TEMPLATE_HEIGHT / processed.shape[0]))
                fits = any(
                    mask.shape[0] <= TEMPLATE_HEIGHT and mask.shape[1] <= resized_width
                    for mask in scaled_masks
                )
                scores.append(1.0 if fits else float("inf"))
                continue
            offset_x = day_region.x() - widest_region.x()
            sub = processed[:, offset_x : offset_x + day_region.width()]
            # Normalizing to the template height also keeps an accidental full-screen selection from
            # stalling the GUI thread with a native-resolution match.
            scores.append(_match_mask(_white_mask(resize_to_height(sub, TEMPLATE_HEIGHT)), scaled_masks))
        result = (scores[0], scores[1], scores[2])
        self._last_scores = result
        return result

    @staticmethod
    def _detect_clipped(
        frame: QImage,
        day_regions: tuple[QRect, ...],
        templates: _DayTemplates,
        hdr: bool,
    ) -> tuple[float, float, float]:
        """Fallback path when wider DAY II/III regions extend outside the frame bounds."""
        scores: list[float] = []
        for scaled_masks, day_region in zip(templates.scaled_masks, day_regions, strict=True):
            image = crop_rgb(frame, day_region)
            if image is None:
                scores.append(float("inf"))
                continue
            if hdr:
                image = hdr_to_sdr(image)
            scores.append(_match_mask(_white_mask(resize_to_height(image, TEMPLATE_HEIGHT)), scaled_masks))
        return (scores[0], scores[1], scores[2])


def _white_mask(image: np.ndarray) -> np.ndarray:
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_RGB2HSV), _MASK_LOWER_WHITE, _MASK_UPPER_WHITE)


def _scale_mask(mask: np.ndarray) -> tuple[np.ndarray, ...]:
    height, width = mask.shape
    return tuple(cv2.resize(mask, (int(width * scale), int(height * scale))) for scale in _SCALES)


def _match_mask(image: np.ndarray, scaled_masks: tuple[np.ndarray, ...]) -> float:
    empty_mask = cv2.countNonZero(image) == 0
    score = float("inf")
    for resized in scaled_masks:
        if resized.shape[0] > image.shape[0] or resized.shape[1] > image.shape[1]:
            continue
        if empty_mask:
            # OpenCV returns 1.0 for a zero-energy image window with TM_SQDIFF_NORMED.
            return 1.0
        score = min(score, cv2.minMaxLoc(cv2.matchTemplate(image, resized, cv2.TM_SQDIFF_NORMED))[0])
    return score
