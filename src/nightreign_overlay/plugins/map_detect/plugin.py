"""Map information plugin: faithful trigger state machine with serialized background detection."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np
from PyQt6.QtCore import QRect, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QWidget
from qfluentwidgets import InfoBar, InfoBarPosition

from nightreign_overlay.core.debug import DebugImageApi
from nightreign_overlay.core.failure_streak import FailureStreak
from nightreign_overlay.core.i18n import tr as core_tr
from nightreign_overlay.core.notifications import DiagnosticNotice
from nightreign_overlay.core.screens import mapping_for_rect
from nightreign_overlay.plugin import Plugin, PluginKind, PluginManifest
from nightreign_overlay.plugins.capture.api import CaptureApi, FrameCaptured, crop_rgb
from nightreign_overlay.plugins.day_timer.api import DayStarted
from nightreign_overlay.plugins.input.api import HotkeyApi, HotkeyBinding
from nightreign_overlay.plugins.map_detect import manual_workflow
from nightreign_overlay.plugins.map_detect.api import MapRecognitionApi
from nightreign_overlay.plugins.map_detect.browser import MapBrowserWindow
from nightreign_overlay.plugins.map_detect.config import MapDetectConfig, MapDetectionSettings
from nightreign_overlay.plugins.map_detect.controls import MapControlsOverlay
from nightreign_overlay.plugins.map_detect.detector import MapDetector, MapDetectParam, MapDetectResult
from nightreign_overlay.plugins.map_detect.frame_sampling import (
    crop_rgb_for_check,
    prepare_hdr_image,
    region_fingerprint,
)
from nightreign_overlay.plugins.map_detect.issue_reports import save_issue_report
from nightreign_overlay.plugins.map_detect.localization import load_names
from nightreign_overlay.plugins.map_detect.manual_catalog import ManualFilterCatalog, NamedPoint, PoiChoice
from nightreign_overlay.plugins.map_detect.manual_filter import ManualFilterOverlay
from nightreign_overlay.plugins.map_detect.map_info import STD_MAP_SIZE, MapPattern, Position
from nightreign_overlay.plugins.map_detect.overlay import MapInfoOverlay, MapOverlayState
from nightreign_overlay.plugins.map_detect.resources import terrain_ids
from nightreign_overlay.plugins.map_detect.settings_ui import build_map_settings_panel
from nightreign_overlay.plugins.map_detect.stability import MapStability, map_stability_sample
from nightreign_overlay.plugins.region.api import RegionApi
from nightreign_overlay.ui.overlay import OverlayConfig, OverlayManager

_REGION_KEY = "map_detect.map_region"
_REGION_COLOR = "#4384b9"
# 320x320 matches full-res CLAHE accuracy across all 696 benchmark samples while running ~30x faster.
_CHECK_HDR_MAX_SIZE = 320
_MANUAL_APPLY_LIMIT = manual_workflow.MANUAL_APPLY_LIMIT

_ACTIONS = (
    "calibrate_region",
    "recognize",
    "toggle",
    "next_result",
    "previous_result",
    "next_crystal",
    "previous_crystal",
    "manual_filter",
    "force_display",
)


class _NoopDebugImageApi:
    """Fallback debug sink when no debug image service is registered."""

    def save(self, *args: Any, **kwargs: Any) -> bool:
        return False


class MatchFlag(Enum):
    """Clear existing pixels in PREPARE, then wait for stable full-map frames in TRUE."""

    FALSE = 0
    PREPARE = 1
    TRUE = 2


@dataclass(frozen=True)
class _Job:
    """Immutable work item crossing from the Qt GUI thread to the single worker thread."""

    generation: int
    region: tuple[int, int, int, int]
    image: np.ndarray
    hdr: bool
    settings: MapDetectionSettings
    topk: int
    stage: str
    captured_at: float
    manual_revision: int = 0
    poi_position: Position | None = None
    earth_shifting: int | None = None
    nightlord: int | None = None
    pattern_ids: tuple[int, ...] = ()
    fingerprint: bytes | None = None
    downsampled: bool = False


@dataclass(frozen=True)
class _CheckCacheEntry:
    """Cached outcome of the most recent full-map check for unchanged-frame short-circuiting."""

    generation: int
    region: tuple[int, int, int, int]
    hdr: bool
    full_map_params: tuple[tuple[int, ...], float]
    fingerprint: bytes
    is_full_map: bool
    stability_sample: np.ndarray | None


def _full_map_params(settings: MapDetectionSettings) -> tuple[tuple[int, ...], float]:
    """Extract only the parameters that affect full-map open/closed classification."""
    return (settings.full_map_hough_circle_thres, settings.full_map_error_threshold)


class _RecognitionService(MapRecognitionApi):
    """Expose map recognition readiness to peer plugins such as day_timer."""

    def __init__(self, plugin: MapDetectPlugin) -> None:
        self._plugin = plugin

    def ready(self) -> bool:
        return (
            self._plugin._active
            and not self._plugin._manual_filtering
            and self._plugin._flag != MatchFlag.FALSE
        )


class MapDetectPlugin(Plugin):
    """Coordinate background map recognition, overlays, manual filtering, and hotkeys."""

    manifest = PluginManifest(
        id="map_detect",
        kind=PluginKind.FEATURE,
        icon="GLOBE",
        requires=("capture", "input", "region"),
        optional=("day_timer",),
        order=30,
    )
    _completed = pyqtSignal(object, object, object)
    _force_display_text_changed = pyqtSignal(str)

    # Lifecycle ---------------------------------------------------------------------------------

    def on_load(self) -> None:
        """Initialize plugin configuration and non-UI runtime state."""
        self.config = self.ctx.config(MapDetectConfig)
        self._game_version = self.config.game_version.value
        self._window_config = self.ctx.config(OverlayConfig, "window")
        self._window_config.input_mode.set("passthrough")
        self._overlay: MapInfoOverlay | None = None
        self._manual_overlay: ManualFilterOverlay | None = None
        self._controls: MapControlsOverlay | None = None
        self._detector: MapDetector | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._active = False
        self._busy = False
        self._pending_job: _Job | None = None
        self._calibrating = False
        self._generation = 0
        self._region: QRect | None = None
        self._flag = MatchFlag.TRUE
        self._stability = MapStability()
        self._current_is_full_map = False
        self._map_overlay_visible = False
        self.config.force_display.valueChanged.connect(self._on_force_display_changed)
        self._manual_filtering = False
        self._manual_catalog: ManualFilterCatalog | None = None
        self._manual_revision = 0
        self._manual_auto_in_flight = False
        self._manual_capture_in_progress = False
        self._manual_entry_recognition = False
        self._last_match = 0.0
        self._last_check_cache: _CheckCacheEntry | None = None
        self._last_check_frame: FrameCaptured | None = None
        self._completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)
        self._browser: MapBrowserWindow | None = None
        self._issue_game_image: np.ndarray | None = None
        self._issue_pattern_id: int | None = None
        self._issue_error: int | None = None
        self._issue_captured_at: float | None = None
        self._issue_recognized_at: datetime | None = None

    def _invalidate_check_cache(self) -> None:
        """Clear cached unchanged-frame state whenever detection context changes."""
        self._last_check_cache = None
        self._last_check_frame = None

    def _create_overlays(self, manager: OverlayManager) -> None:
        """Construct map info, manual filter, and floating toolbar overlays."""
        self._overlay = MapInfoOverlay(manager, self._window_config, self.ctx.tr)
        self.ctx.on_cleanup(self._overlay.dispose)
        names = load_names(self.ctx.language, game_version=self._game_version)
        earth_shiftings = [
            (earth_shifting, names.get(200000 + earth_shifting, str(earth_shifting)))
            for earth_shifting in terrain_ids(self._game_version)
        ]
        nightlords = [(nightlord, names.get(100000 + nightlord, str(nightlord))) for nightlord in range(10)]
        self._manual_overlay = ManualFilterOverlay(manager, self.ctx.tr, earth_shiftings, nightlords)
        self._manual_overlay.earthShiftingChanged.connect(self._on_manual_parameters_changed)
        self._manual_overlay.nightlordChanged.connect(self._on_manual_parameters_changed)
        self._manual_overlay.poiChoiceChanged.connect(self._on_manual_poi_choice)
        self._manual_overlay.autoRecognizeRequested.connect(self._request_manual_auto_recognition)
        self._manual_overlay.applyRequested.connect(self._apply_manual_candidates)
        self._manual_overlay.mapIdSelected.connect(self._apply_manual_candidates)
        self.ctx.on_cleanup(self._manual_overlay.dispose)
        self._controls = MapControlsOverlay(
            self._overlay, self._manual_overlay, self.ctx.tr, self._callbacks()
        )
        self.ctx.on_cleanup(self._controls.dispose)

    def on_activate(self) -> None:
        """Bind overlays, worker thread, event subscriptions, hotkeys, and capture stream."""
        self._detection_failures = FailureStreak(self.ctx.log, "Map detection")
        self._active = True
        self._generation += 1
        self._region = None
        self._flag = MatchFlag.PREPARE
        self._stability.reset()
        self._invalidate_check_cache()
        self._current_is_full_map = self._map_overlay_visible = False
        self._manual_filtering = False

        manager = self.ctx.services.require(OverlayManager)
        self._create_overlays(manager)
        self.config.keep_game_focus.valueChanged.connect(self._set_keep_game_focus)
        self.ctx.on_cleanup(
            lambda: self.config.keep_game_focus.valueChanged.disconnect(self._set_keep_game_focus)
        )
        self._set_keep_game_focus(self.config.keep_game_focus.value)
        if self._force_display:
            self._on_force_display_changed(True)

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="map-detect")
        self.ctx.on_cleanup(self._stop_worker)
        self.ctx.provide(MapRecognitionApi, _RecognitionService(self))
        self.ctx.subscribe(DayStarted, self._on_day_started)
        self.ctx.subscribe(FrameCaptured, self._on_frame)

        hotkeys = self.ctx.services.require(HotkeyApi)
        for action, callback in self._callbacks().items():
            if action not in _ACTIONS:
                continue
            key = f"{self.id}.{action}"
            hotkeys.register(key, HotkeyBinding(None), callback)
            self.ctx.on_cleanup(lambda key=key: hotkeys.unregister(key))
        capture = self.ctx.services.require(CaptureApi)
        capture.acquire_stream(self.id)
        self.ctx.on_cleanup(lambda: capture.release_stream(self.id))

    def on_deactivate(self) -> None:
        """Reset activation state and close any open map browser."""
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        self._active = False
        self._generation += 1
        self._stability.reset()
        self._invalidate_check_cache()
        self._overlay = None
        self._manual_overlay = None
        self._controls = None
        self._manual_filtering = False
        self._manual_revision += 1
        self._manual_auto_in_flight = False
        self._manual_capture_in_progress = False
        self._manual_entry_recognition = False

    def _stop_worker(self) -> None:
        self._active = False
        self._generation += 1
        self._stability.reset()
        self._invalidate_check_cache()
        if self._executor is not None:
            # Finish the single running native OpenCV call before disposing its resources.
            self._executor.shutdown(wait=True, cancel_futures=True)
        self._executor = self._detector = None
        self._busy = False

    # Controls and display state ----------------------------------------------------------------

    def _set_keep_game_focus(self, enabled: bool) -> None:
        for window in (self._overlay, self._manual_overlay, self._controls):
            if window is not None:
                window.set_keep_game_focus(enabled)

    def _callbacks(self) -> dict[str, Any]:
        return {
            "calibrate_region": self._calibrate_region,
            "recognize": self._request_visible_match,
            "toggle": self._toggle_overlay,
            "next_result": lambda: self._cycle("next_overlay_image"),
            "previous_result": lambda: self._cycle("last_overlay_image"),
            "next_crystal": lambda: self._cycle("next_crystal_layout"),
            "previous_crystal": lambda: self._cycle("last_crystal_layout"),
            "manual_filter": self._toggle_manual_filter,
            "force_display": self._toggle_force_display,
            "issue_report": self._record_map_issue,
        }

    def _overlay_accepts_hotkeys(self) -> bool:
        return self._map_overlay_visible and self._overlay is not None and self._overlay.isVisible()

    def _request_visible_match(self) -> None:
        if self._overlay_accepts_hotkeys():
            self._request_match()

    def _request_match(self) -> None:
        if self._manual_filtering:
            return
        self._generation += 1
        self._flag = MatchFlag.PREPARE
        self._stability.reset()
        self._invalidate_check_cache()
        if self._overlay is not None and self._overlay.map_pattern_matching:
            self._overlay.update_ui_state(MapOverlayState(map_pattern_matching=False))
        self.ctx.log.info("Set to detect map pattern once.")

    def _on_day_started(self, event: DayStarted) -> None:
        if event.day == 1:
            self._request_match()

    def _set_overlay_visible(self, visible: bool) -> None:
        if self._overlay is None or self._region is None:
            return
        visible = visible or self._force_display
        if visible:
            self._overlay.set_map_region(self._region)
        self._overlay.update_ui_state(MapOverlayState(opacity=1.0 if visible else 0.0))
        self._map_overlay_visible = visible

    def _force_display_text(self) -> str:
        action = "exit" if self._force_display else "enter"
        return self.ctx.tr(f"settings.force_display.{action}")

    @property
    def _force_display(self) -> bool:
        return self.config.force_display.value

    def _toggle_force_display(self) -> None:
        if not self._active:
            return
        if not self._force_display:
            region = self.ctx.services.require(RegionApi).region(_REGION_KEY)
            if region is None:
                self.ctx.log.debug("Calibrate the map region before enabling forced display.")
                self._notify_map_failure("map_calibrate")
                return
            if region != self._region:
                self._region = QRect(region)
                self._request_match()
        self.config.force_display.set(not self._force_display)

    def _on_force_display_changed(self, enabled: bool) -> None:
        self._force_display_text_changed.emit(self._force_display_text())
        if not self._active:
            return
        if enabled and self._region is None:
            self._region = self.ctx.services.require(RegionApi).region(_REGION_KEY)
        # Display gates are separate from _current_is_full_map and the job state machine.
        self._set_overlay_visible(self._current_is_full_map)
        if self._manual_overlay is not None:
            self._manual_overlay.set_map_open(self._current_is_full_map or enabled)
        if self._controls is not None:
            self._controls.sync_from_map()

    def _toggle_overlay(self) -> None:
        self._set_overlay_visible(not self._map_overlay_visible)

    def _cycle(self, method: str) -> None:
        if self._overlay_accepts_hotkeys():
            getattr(self._overlay, method)()

    def _schedule(self, delay_ms: int, callback: Any) -> None:
        """Schedule a single-shot GUI-thread callback via module-level QTimer."""
        QTimer.singleShot(delay_ms, callback)

    def _notify_map_failure(self, key: str) -> None:
        self.ctx.publish(DiagnosticNotice(self.ctx.tr("plugin.name"), core_tr(f"diagnostics.{key}")))

    # Manual-filter delegates -------------------------------------------------------------------

    def _toggle_manual_filter(self) -> None:
        manual_workflow.toggle_manual_filter(self, _REGION_KEY)

    def _capture_manual_entry(self, revision: int) -> None:
        manual_workflow.capture_manual_entry(self, revision, _REGION_KEY)

    def _exit_manual_filter(self) -> None:
        manual_workflow.exit_manual_filter(self)

    def _on_manual_parameters_changed(self, _value: object) -> None:
        manual_workflow.on_manual_parameters_changed(self)

    def _on_manual_poi_choice(self, pos: Position | NamedPoint, choice: PoiChoice) -> None:
        manual_workflow.on_manual_poi_choice(self, pos, choice)

    def _rematch_manual_filter(self) -> None:
        manual_workflow.rematch_manual_filter(self)

    def _apply_manual_candidates(self, map_id: int | None = None) -> None:
        manual_workflow.apply_manual_candidates(self, map_id)

    def _request_manual_auto_recognition(self, pos: Position) -> None:
        manual_workflow.request_manual_auto_recognition(self, pos)

    def _capture_manual_poi(self, pos: Position, revision: int) -> None:
        manual_workflow.capture_manual_poi(self, pos, revision, _REGION_KEY)

    def _finish_manual_filter(self, patterns: list[MapPattern], nightlord: int | None) -> None:
        manual_workflow.finish_manual_filter(self, patterns, nightlord)

    # Issue reporting ---------------------------------------------------------------------------

    def _has_reportable_overlay(self) -> bool:
        return (
            self._controls is not None
            and self._overlay is not None
            and self._issue_pattern_id is not None
            and bool(self._overlay.overlay_images)
            and self._overlay.map_pattern_idx is not None
            and self._overlay.map_pattern_idx < len(self._overlay.overlay_images)
        )

    def _record_map_issue(self) -> None:
        if not self._has_reportable_overlay():
            self.ctx.log.warning("Map issue report requested without a completed map recognition result")
            return
        assert self._overlay is not None and self._controls is not None
        assert self._issue_pattern_id is not None and self._overlay.map_pattern_idx is not None
        has_game_img = self._issue_game_image is not None and self._issue_game_image.size > 0
        self.ctx.log.info(
            "Saving map issue report for map #%s (game map screenshot: %s, overlay: available)",
            self._issue_pattern_id,
            "available" if has_game_img else "unavailable",
        )
        try:
            save_issue_report(
                self._issue_game_image,
                self._overlay.overlay_images[self._overlay.map_pattern_idx],
                game_version=self._game_version,
                map_id=self._issue_pattern_id,
                recognized_at=self._issue_recognized_at or datetime.now().astimezone(),
                error=self._issue_error,
            )
        except Exception:
            self.ctx.log.exception("Failed to save map recognition issue report")
            return
        self.ctx.log.info(
            "Map issue report saved for map #%s (game map screenshot: %s, overlay: saved)",
            self._issue_pattern_id,
            "saved" if has_game_img else "not saved",
        )
        self._controls.show_issue_status()

    # Frame ingestion and unchanged-frame short-circuit -----------------------------------------

    def _cache_matches_frame(
        self, frame: FrameCaptured, region: QRect, settings: MapDetectionSettings, fp: bytes | None
    ) -> _CheckCacheEntry | None:
        """Return the active check cache entry if it matches this frame's region and settings."""
        cache = self._last_check_cache
        if fp is None or cache is None or self._flag == MatchFlag.PREPARE:
            return None
        matches = (
            cache.generation == self._generation
            and cache.region == region.getRect()
            and cache.hdr == frame.hdr
            and cache.full_map_params == _full_map_params(settings)
            and cache.fingerprint == fp
        )
        if not matches:
            return None
        interval_expired = (
            not self._manual_filtering
            and time.monotonic() - self._last_match > self.config.map_pattern_match_interval.value
        )
        return None if interval_expired else cache

    def _advance_cached_open_stability(
        self, frame: FrameCaptured, region: QRect, settings: MapDetectionSettings, sample: np.ndarray
    ) -> None:
        """Feed a static open-map frame directly into MapStability without re-running detection."""
        if not self._stability.observe(
            sample,
            frame.captured_at,
            True,
            settings.map_stability_change_threshold,
            settings.map_stability_duration,
        ):
            return
        full_img = crop_rgb(frame.image, region)
        if full_img is None or full_img.shape[:2] != (region.height(), region.width()):
            self._stability.reset()
            return
        self._submit(
            _Job(
                self._generation,
                region.getRect(),
                full_img,
                frame.hdr,
                settings,
                self.config.return_topk.value,
                "terrain",
                captured_at=frame.captured_at,
            )
        )

    def _try_short_circuit_unchanged(
        self, frame: FrameCaptured, region: QRect, settings: MapDetectionSettings, fp: bytes | None
    ) -> bool:
        """Skip cropping and worker execution when region pixels are unchanged from last check."""
        cache = self._cache_matches_frame(frame, region, settings, fp)
        if cache is None:
            return False
        # Closed map unchanged: no visibility transition or stability progress needed.
        if not cache.is_full_map and not self._current_is_full_map:
            if self._flag == MatchFlag.TRUE and not self._manual_filtering:
                self._stability.reset()
            return True
        if self._manual_filtering or not (cache.is_full_map and self._current_is_full_map):
            return False
        if self._flag == MatchFlag.FALSE:
            return True
        if self._flag == MatchFlag.TRUE and cache.stability_sample is not None:
            self._advance_cached_open_stability(frame, region, settings, cache.stability_sample)
            return True
        return False

    def _sync_manual_region(self, region: QRect | None) -> bool:
        """Keep the manual-filter overlay aligned to region updates; return False to skip frame."""
        if region is None:
            self._exit_manual_filter()
            return False
        if region != self._region:
            self._region = QRect(region)
            self._invalidate_check_cache()
            if self._manual_overlay is not None:
                self._manual_overlay.set_map_region(self._region)
        # Desktop capture can include the choice panel over the map.
        return not (
            self._manual_overlay is not None
            and (self._manual_overlay.inline_choices_open or self._manual_overlay.map_id_choices_open)
        )

    def _sync_region_for_frame(self, region: QRect | None) -> bool:
        """Apply region changes or manual-filter guards; return False if frame should be skipped."""
        if self._manual_filtering and not self._sync_manual_region(region):
            return False
        if region != self._region:
            self._region = QRect(region) if region is not None else None
            self._request_match()
            if self._force_display and region is not None:
                self._set_overlay_visible(True)
        if region is None:
            # No calibrated map region: reset stability and hide any stale overlay image.
            self._stability.reset()
            self._invalidate_check_cache()
            if self._overlay is not None:
                self._overlay.update_ui_state(
                    MapOverlayState(opacity=0.0, clear_image=True, display_crystal_layout=False)
                )
            self._map_overlay_visible = self._current_is_full_map = False
            return False
        return True

    def _on_frame(self, frame: FrameCaptured) -> None:
        """Handle a periodic captured frame with unchanged-ROI and downsampled check fast paths."""
        if not self._active or self._calibrating or self._manual_capture_in_progress:
            return
        region = self.ctx.services.require(RegionApi).region(_REGION_KEY)
        if not self._sync_region_for_frame(region) or region is None or self._busy:
            return

        settings = self.config.snapshot()
        fp = region_fingerprint(frame.image, region)
        if self._try_short_circuit_unchanged(frame, region, settings, fp):
            return

        image, downsampled = crop_rgb_for_check(
            frame.image, region, max_side=_CHECK_HDR_MAX_SIZE, downsample_above=STD_MAP_SIZE[0]
        )
        if image is None:
            self._stability.reset()
            return
        self._last_check_frame = frame if downsampled else None
        self._submit(
            _Job(
                self._generation,
                region.getRect(),
                image,
                frame.hdr,
                settings,
                self.config.return_topk.value,
                "check",
                captured_at=frame.captured_at,
                fingerprint=fp,
                downsampled=downsampled,
            )
        )

    # Worker execution and stage completion -----------------------------------------------------

    def _submit(self, job: _Job) -> None:
        if self._executor is None:
            return
        self._busy = True
        self._pending_job = job
        future = self._executor.submit(self._run_job, job)
        future.add_done_callback(lambda result: self._deliver(job, result))

    def _deliver(self, job: _Job, future: Future[MapDetectResult]) -> None:
        try:
            self._completed.emit(job, future.result(), None)
        except Exception as exc:
            self._completed.emit(job, None, exc)

    def _run_job(self, job: _Job) -> MapDetectResult:
        """Execute one serialized detection job on the worker thread without touching Qt."""
        if self._detector is None:
            self._detector = MapDetector(
                job.settings, language=self.ctx.language, game_version=self._game_version
            )
        self._detector.config = job.settings

        # Check stages: downscale before CLAHE so 4K HDR combat frames avoid full-res LAB passes.
        if job.stage in ("check", "entry_check"):
            check_img = prepare_hdr_image(job.image, max_side=_CHECK_HDR_MAX_SIZE) if job.hdr else job.image
            result = self._detector.detect(
                MapDetectParam(map_region=job.region, img=check_img, do_match_full_map=True)
            )
            # Keep the unnormalized source crop on result.img; terrain normalizes once if matched.
            result.img = job.image
            return result

        # Terrain and single-POI stages resize to 750x750 max before HDR CLAHE normalization.
        if job.stage in ("terrain", "entry_terrain"):
            terrain_img = prepare_hdr_image(job.image, max_side=STD_MAP_SIZE[0]) if job.hdr else job.image
            return self._detector.detect(
                MapDetectParam(map_region=job.region, img=terrain_img, do_match_earth_shifting=True)
            )

        if job.stage == "poi":
            poi_img = prepare_hdr_image(job.image, max_side=STD_MAP_SIZE[0]) if job.hdr else job.image
            return self._detector.detect(
                MapDetectParam(
                    map_region=job.region,
                    img=poi_img,
                    earth_shifting=job.earth_shifting,
                    poi_positions=[job.poi_position],
                    nightlord=job.nightlord,
                )
            )

        # Direct draw stage renders known pattern IDs without running image matching.
        if job.stage == "draw":
            return self._detector.detect(
                MapDetectParam(
                    map_region=job.region,
                    draw_pattern_ids=list(job.pattern_ids),
                    nightlord=job.nightlord,
                )
            )

        # Pattern stage reuses the already-normalized image passed forward from terrain matching.
        return self._detector.detect(
            MapDetectParam(
                map_region=job.region,
                img=job.image,
                earth_shifting=job.earth_shifting if job.stage == "entry_boss" else int(job.stage),
                do_match_pattern=True,
                return_pattern_topk=job.topk,
            )
        )

    def _handle_region_mismatch(self, job: _Job) -> None:
        if job.stage.startswith("entry_"):
            manual_workflow.reset_manual_entry_prompt(self)
        elif job.stage == "poi":
            manual_workflow.abort_manual_auto_recognition(self)
        else:
            self._request_match()

    def _handle_job_error(self, job: _Job, error: Exception | None) -> None:
        self._stability.reset()
        self._invalidate_check_cache()
        if isinstance(error, FileNotFoundError) and not self._detection_failures.count:
            self._notify_map_failure("resources_missing")
        self._detection_failures.failed(f"stage={job.stage}, error={error}", error)
        if self._overlay is not None:
            self._overlay.update_ui_state(MapOverlayState(map_pattern_matching=False))
        if job.stage == "poi" and self._manual_overlay is not None:
            self._notify_map_failure("map_no_match")
            self._manual_auto_in_flight = False
            self._manual_overlay.set_auto_recognizing(None)
        if job.stage.startswith("entry_"):
            manual_workflow.reset_manual_entry_prompt(self)

    def _save_stage_debug_images(self, job: _Job, result: MapDetectResult) -> None:
        """Persist optional diagnostic captures when the debug image service is active."""
        debug = self.ctx.services.get(DebugImageApi) or _NoopDebugImageApi()
        if job.stage == "check":
            debug.save(
                "map_full_map",
                job.image,
                {"is_full_map": result.is_full_map, "score": result.full_map_score, "region": job.region},
                cooldown_seconds=600,
            )
        elif job.stage == "terrain":
            debug.save(
                "map_terrain",
                job.image,
                {
                    "earth_shifting": result.earth_shifting,
                    "score": result.earth_shifting_score,
                    "region": job.region,
                },
            )
        elif job.stage == "poi":
            for name, image in (result.debug_images or {}).items():
                debug.save(
                    name,
                    image,
                    {"poi_types": result.poi_types, "poi_scores": result.poi_scores, "region": job.region},
                )
        elif job.stage.isdigit():
            debug.save(
                "map_nightlord",
                job.image,
                {"nightlord": result.nightlord, "score": result.nightlord_score, "region": job.region},
            )
            for name, image in (result.debug_images or {}).items():
                debug.save(
                    name,
                    image,
                    {
                        "earth_shifting": job.earth_shifting,
                        "nightlord": result.nightlord,
                        "nightlord_score": result.nightlord_score,
                        "patterns": [pattern.id for pattern in result.patterns or []],
                        "region": job.region,
                    },
                )

    def _apply_rendered_patterns(
        self, job: _Job, result: MapDetectResult, *, earth_shifting: int | None
    ) -> None:
        """Record issue-report snapshot and display rendered pattern overlays."""
        assert self._overlay is not None
        self._last_match = time.monotonic()
        self._issue_game_image = job.image.copy() if job.image.size else None
        self._issue_pattern_id = result.patterns[0].id if result.patterns else None
        self._issue_error = result.pattern_errors[0] if result.pattern_errors else None
        self._issue_captured_at = job.captured_at
        self._issue_recognized_at = datetime.now().astimezone()
        self._overlay.update_ui_state(
            MapOverlayState(
                overlay_images=result.overlay_images,
                map_pattern_match_time=time.time(),
                map_pattern_matching=False,
                display_crystal_layout=(earth_shifting == 4),
            )
        )

    def _resolve_terrain_image(self, job: _Job, result: MapDetectResult) -> np.ndarray:
        """Recover full-res region image once when a downsampled check completes stability."""
        if (
            job.downsampled
            and self._last_check_frame is not None
            and self._last_check_frame.captured_at == job.captured_at
        ):
            full_img = crop_rgb(self._last_check_frame.image, QRect(*job.region))
            if full_img is not None and full_img.shape[:2] == (job.region[3], job.region[2]):
                return full_img
        return result.img

    def _store_check_cache(self, job: _Job, full_map: bool, sample: np.ndarray | None) -> None:
        if job.fingerprint is not None and job.generation == self._generation:
            self._last_check_cache = _CheckCacheEntry(
                job.generation,
                job.region,
                job.hdr,
                _full_map_params(job.settings),
                job.fingerprint,
                full_map,
                sample,
            )

    def _handle_check_result(self, job: _Job, result: MapDetectResult) -> None:
        """Update map visibility, unchanged-frame cache, and stability gate from a check job."""
        assert self._overlay is not None
        if (
            self._manual_filtering
            and self._manual_overlay is not None
            and (self._manual_overlay.inline_choices_open or self._manual_overlay.map_id_choices_open)
        ):
            return
        full_map = bool(result.is_full_map)
        if full_map != self._current_is_full_map:
            self._current_is_full_map = full_map
            self._set_overlay_visible(full_map)
        if self._manual_filtering:
            if self._manual_overlay is not None:
                self._manual_overlay.set_map_open(full_map or self._force_display)
            self._store_check_cache(job, full_map, None)
            return

        now = time.monotonic()
        if now - self._last_match > self.config.map_pattern_match_interval.value:
            self._request_match()
            self._last_match = now

        sample: np.ndarray | None = None
        if self._flag == MatchFlag.PREPARE:
            self._flag = MatchFlag.TRUE
            self._stability.reset()
            self._overlay.update_ui_state(
                MapOverlayState(
                    clear_image=True,
                    map_pattern_match_time=0,
                    map_pattern_matching=False,
                    display_crystal_layout=False,
                )
            )
        elif self._flag == MatchFlag.TRUE:
            # Compare raw pixels: HDR normalization can erase fade luminance changes.
            sample = map_stability_sample(job.image) if full_map else None
            if self._stability.observe(
                sample,
                job.captured_at,
                full_map,
                job.settings.map_stability_change_threshold,
                job.settings.map_stability_duration,
            ):
                terrain_img = self._resolve_terrain_image(job, result)
                self._submit(
                    _Job(
                        self._generation,
                        job.region,
                        terrain_img,
                        job.hdr,
                        job.settings,
                        job.topk,
                        "terrain",
                        captured_at=job.captured_at,
                    )
                )
        self._store_check_cache(job, full_map, sample)

    def _handle_terrain_result(self, job: _Job, result: MapDetectResult) -> None:
        assert self._overlay is not None
        if result.earth_shifting is None:
            return
        self._flag = MatchFlag.FALSE
        self._stability.reset()
        self._overlay.set_map_region(QRect(*job.region))
        self._overlay.update_ui_state(
            MapOverlayState(clear_image=True, map_pattern_matching=True, opacity=1.0)
        )
        self._submit(
            _Job(
                self._generation,
                job.region,
                result.img,
                False,
                job.settings,
                job.topk,
                str(result.earth_shifting),
                captured_at=job.captured_at,
            )
        )

    def _dispatch_stage_result(self, job: _Job, result: MapDetectResult) -> None:
        """Route a validated, non-error worker result to its stage handler."""
        if job.stage.startswith("entry_"):
            manual_workflow.handle_entry_stage(self, job, result)
            return
        self._save_stage_debug_images(job, result)
        if job.stage == "poi":
            manual_workflow.complete_manual_auto_recognition(self, job, result)
        elif job.stage == "draw":
            self._apply_rendered_patterns(job, result, earth_shifting=job.earth_shifting)
        elif job.stage == "check":
            self._handle_check_result(job, result)
        elif job.stage == "terrain":
            self._handle_terrain_result(job, result)
        else:
            self._apply_rendered_patterns(job, result, earth_shifting=int(job.stage))

    def _on_completed(self, job: _Job, result: MapDetectResult | None, error: Exception | None) -> None:
        """Validate generation/region invariants and dispatch worker completion onto the GUI thread."""
        # A result queued before hot reactivation must not clear the new activation's busy flag.
        if not self._active or job is not self._pending_job:
            return
        self._busy = False
        self._pending_job = None
        if job.generation != self._generation or self._overlay is None:
            return
        if job.stage.startswith("entry_") and job.manual_revision != self._manual_revision:
            return
        current_region = self.ctx.services.require(RegionApi).region(_REGION_KEY)
        if current_region is None or current_region.getRect() != job.region:
            self._handle_region_mismatch(job)
            return
        if error is not None or result is None:
            self._handle_job_error(job, error)
            return
        self._detection_failures.recovered()
        self._dispatch_stage_result(job, result)

    # Calibration, settings, and browser --------------------------------------------------------

    def _calibrate_region(self) -> None:
        if self._calibrating:
            return
        self._calibrating = True
        self._generation += 1
        self._stability.reset()
        self._invalidate_check_cache()
        rect = None
        try:
            regions = self.ctx.services.require(RegionApi)
            rect = regions.request_region(
                _REGION_KEY,
                self.ctx.tr("settings.calibrate_region.annotate"),
                _REGION_COLOR,
            )
            if rect is not None:
                # Legacy clamps to a square at the selected top-left, rather than recentering.
                side = min(rect.width(), rect.height())
                ratio = mapping_for_rect(rect, QGuiApplication.screens()).ratio
                # Preserve the old truncation to whole logical pixels at fractional DPI.
                side = int(int(side / ratio) * ratio)
                rect = QRect(rect.x(), rect.y(), side, side)
                regions.save_region(_REGION_KEY, rect)
                self._region = rect
        finally:
            self._calibrating = False
            # Canceling an idle selector leaves existing information intact; rearm interrupted jobs.
            if rect is not None or (self._overlay is not None and self._overlay.map_pattern_matching):
                self._request_match()

    def create_settings_widget(self, parent: QWidget) -> QWidget:
        """Create the plugin settings panel."""
        return build_map_settings_panel(
            self,
            parent,
            actions=_ACTIONS,
            region_key=_REGION_KEY,
            region_color=_REGION_COLOR,
        )

    def _show_version_restart_hint(self, _index: int) -> None:
        if self.config.game_version.value == self._game_version:
            return
        combo = self.sender()
        if isinstance(combo, QWidget):
            InfoBar.warning(
                self.ctx.tr("settings.game_version.title"),
                self.ctx.tr("settings.game_version.restart"),
                duration=6000,
                position=InfoBarPosition.TOP,
                parent=combo.window(),
            )

    def _open_browser(self) -> None:
        if self._browser is None:
            self._browser = MapBrowserWindow(self.ctx.tr, self.ctx.language, game_version=self._game_version)
        self._browser.show()
        self._browser.raise_()
        self._browser.activateWindow()

    def reset_settings(self) -> None:
        """Restore map plugin defaults, hotkeys, and calibrated region."""
        super().reset_settings()
        self._window_config.input_mode.set("passthrough")
        hotkeys = self.ctx.services.require(HotkeyApi)
        for action in _ACTIONS:
            hotkeys.set_binding(f"{self.id}.{action}", HotkeyBinding(None))
        if (regions := self.ctx.services.get(RegionApi)) is not None:
            regions.clear_region(_REGION_KEY)
        self._exit_manual_filter()
        self._request_match()
