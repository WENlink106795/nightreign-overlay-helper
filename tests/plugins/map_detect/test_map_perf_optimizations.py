"""Regression tests for map_detect performance optimizations and caching invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PyQt6.QtCore import QRect
from PyQt6.QtGui import QColor, QImage

from nightreign_overlay.core.app_config import AppConfig
from nightreign_overlay.core.game_window import GameWindowMonitor
from nightreign_overlay.plugins.capture.api import FrameCaptured, crop_rgb
from nightreign_overlay.plugins.map_detect import plugin as plugin_module
from nightreign_overlay.plugins.map_detect.detector import (
    MapDetector,
    MapDetectResult,
    MapPatternMatchResult,
)
from nightreign_overlay.plugins.map_detect.frame_sampling import (
    crop_rgb_for_check,
    prepare_hdr_image,
    region_fingerprint,
)
from nightreign_overlay.plugins.map_detect.plugin import MapDetectPlugin, MatchFlag
from nightreign_overlay.plugins.map_detect.poi_cnn import PoiCnn, _extract_padded_crops
from nightreign_overlay.ui.overlay import OverlayManager
from tests.support.feature_fakes import FeatureServices, solid_image
from tests.support.platform import FakeBackend

_REGION = "map_detect.map_region"
_ROOT = Path(plugin_module.__file__).parent


@pytest.mark.parametrize("shape", [(750, 750, 3), (750, 750, 4), (750, 750)])
def test_poi_cnn_numpy_crops_match_pil_bit_for_bit(shape):
    rng = np.random.default_rng(123)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    positions = [(0, 0), (15, 20), (375, 375), (749, 749), (-10, 10), (760, 740)]

    actual = _extract_padded_crops(image, positions)
    rgb = Image.fromarray(image).convert("RGB")
    expected = np.stack([np.asarray(rgb.crop((x - 32, y - 32, x + 32, y + 32))) for x, y in positions])
    np.testing.assert_array_equal(actual, expected)


def test_poi_cnn_disables_ort_thread_spinning():
    cnn = PoiCnn()
    options = cnn.session.get_session_options()
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert options.get_session_config_entry("session.inter_op.allow_spinning") == "0"


@pytest.mark.parametrize(
    "fmt",
    [
        QImage.Format.Format_RGB32,
        QImage.Format.Format_ARGB32,
        QImage.Format.Format_RGBA8888,
        QImage.Format.Format_RGB888,
    ],
)
def test_frame_sampling_fingerprint_and_downsampled_crop_match_rgb_channels(fmt):
    image = QImage(1080, 1080, fmt)
    image.fill(QColor(17, 134, 240))
    region = QRect(40, 60, 960, 960)

    fp1 = region_fingerprint(image, region)
    fp2 = region_fingerprint(image, region)
    assert fp1 is not None and fp1 == fp2

    crop, downsampled = crop_rgb_for_check(image, region, max_side=320)
    assert downsampled and crop is not None
    assert crop.shape == (320, 320, 3)
    np.testing.assert_array_equal(crop[0, 0], np.array([17, 134, 240], dtype=np.uint8))

    region_1080p = QRect(0, 0, 742, 742)
    crop_1080p, downsampled_1080p = crop_rgb_for_check(image, region_1080p, max_side=320)
    assert not downsampled_1080p and crop_1080p is not None
    assert crop_1080p.shape == (742, 742, 3)
    np.testing.assert_array_equal(crop_1080p[0, 0], crop_rgb(image, QRect(0, 0, 1, 1))[0, 0])

    image.setPixelColor(40, 60, QColor(200, 10, 5))
    assert region_fingerprint(image, region) != fp1


def test_prepare_hdr_image_downscales_before_normalization():
    oversized = np.random.default_rng(7).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    normalized = prepare_hdr_image(oversized, max_side=320)
    assert normalized.shape == (320, 320, 3)
    assert normalized.dtype == np.uint8


def test_cached_overlay_render_is_deterministic_and_bit_identical():
    detector = MapDetector(language="en_US")
    pattern = detector.info.patterns[0]
    match = MapPatternMatchResult(pattern=pattern, nightlord=pattern.nightlord, score=0, error=0)
    first = detector._draw_overlay_image(match, (750, 750), 0)
    second = detector._draw_overlay_image(match, (750, 750), 0)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))


def test_plugin_short_circuits_unchanged_closed_and_open_frames(store, tmp_path, monkeypatch):
    fakes = FeatureServices(store, tmp_path)
    backend = FakeBackend()
    manager = OverlayManager(backend, store.bind(AppConfig, "app"), GameWindowMonitor(backend, fakes.events))
    fakes.services.register(OverlayManager, manager)
    plugin = MapDetectPlugin(fakes.context("map_detect", _ROOT))
    plugin.on_load()
    clock = [1000.0]
    monkeypatch.setattr(plugin_module.time, "monotonic", lambda: clock[0])
    try:
        plugin.on_activate()
        fakes.region.regions[_REGION] = plugin._region = QRect(0, 0, 100, 100)
        submitted = []
        monkeypatch.setattr(plugin, "_submit", submitted.append)

        # First closed frame transitions PREPARE -> TRUE and populates check cache.
        img_a = solid_image(100, 100, (10, 20, 30))
        plugin._on_frame(FrameCaptured(img_a, 1000.0))
        assert [job.stage for job in submitted] == ["check"]
        job = submitted.pop()
        plugin._pending_job, plugin._busy = job, True
        plugin._on_completed(job, MapDetectResult(img=job.image, is_full_map=False), None)
        assert plugin._flag == MatchFlag.TRUE

        # Identical second frame short-circuits without submitting another worker job.
        plugin._on_frame(FrameCaptured(img_a, 1000.25))
        assert submitted == []

        # Changing HDR flag invalidates cache and submits a fresh check.
        plugin._on_frame(FrameCaptured(img_a, 1000.5, hdr=True))
        assert [job.stage for job in submitted] == ["check"]
        submitted.clear()

        # Different pixel content invalidates cache and submits a fresh check.
        img_b = solid_image(100, 100, (40, 50, 60))
        plugin._on_frame(FrameCaptured(img_b, 1000.75))
        assert [job.stage for job in submitted] == ["check"]
        job = submitted.pop()
        plugin._pending_job, plugin._busy = job, True
        plugin._on_completed(job, MapDetectResult(img=job.image, is_full_map=True), None)
        assert plugin._current_is_full_map

        # Static open-map frames advance stability directly without re-running full-map check.
        plugin._on_frame(FrameCaptured(img_b, 1001.0))
        assert submitted == []
        plugin._on_frame(FrameCaptured(img_b, 1001.5))
        assert [job.stage for job in submitted] == ["terrain"]
    finally:
        plugin.on_deactivate()
        plugin.ctx.release()
        fakes.input.ctx.release()
