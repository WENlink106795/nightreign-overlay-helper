"""Manual map-filter workflow orchestration extracted from MapDetectPlugin."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtCore import QRect

from nightreign_overlay.plugins.capture.api import CaptureApi, FrameCaptured, crop_rgb
from nightreign_overlay.plugins.map_detect.detector import MapDetectResult
from nightreign_overlay.plugins.map_detect.manual_catalog import ManualFilterCatalog, NamedPoint, PoiChoice
from nightreign_overlay.plugins.map_detect.map_info import MapPattern, Position
from nightreign_overlay.plugins.map_detect.overlay import MapOverlayState
from nightreign_overlay.plugins.region.api import RegionApi

if TYPE_CHECKING:
    from nightreign_overlay.plugins.map_detect.plugin import MapDetectPlugin, _Job

# Manual filtering can be applied early once this few candidate maps remain.
MANUAL_APPLY_LIMIT = 5


def reset_manual_entry_prompt(plugin: MapDetectPlugin) -> None:
    """Fall back to manual terrain selection when automatic entry detection stops."""
    if plugin._manual_overlay is not None:
        plugin._manual_overlay.show_select_earth_shifting()
    finish_manual_entry_recognition(plugin)


def finish_manual_entry_recognition(plugin: MapDetectPlugin) -> None:
    """Clear entry-recognition flags and unhide the manual overlay."""
    plugin._manual_entry_recognition = False
    plugin._manual_capture_in_progress = False
    if plugin._manual_overlay is not None:
        plugin._manual_overlay.set_capture_hidden(False)


def toggle_manual_filter(plugin: MapDetectPlugin, region_key: str) -> None:
    """Enter or leave interactive manual map filtering."""
    if plugin._manual_filtering:
        exit_manual_filter(plugin)
        return
    if not plugin._active or plugin._overlay is None or plugin._manual_overlay is None:
        return
    region = plugin.ctx.services.require(RegionApi).region(region_key)
    if region is None:
        plugin.ctx.log.debug("Cannot enter manual map filtering before the map region is calibrated.")
        plugin._notify_map_failure("map_calibrate")
        return

    plugin._generation += 1
    plugin._manual_revision += 1
    plugin._region = QRect(region)
    plugin._manual_filtering = True
    plugin._stability.reset()
    plugin._invalidate_check_cache()
    if plugin._manual_catalog is None:
        plugin._manual_catalog = ManualFilterCatalog.load(plugin.ctx.language, plugin._game_version)

    plugin._manual_overlay.set_catalog(plugin._manual_catalog)
    plugin._manual_overlay.reset_selection()
    rematch_manual_filter(plugin)
    plugin._manual_overlay.set_map_region(plugin._region)
    # Show the manual overlay immediately while entry recognition runs asynchronously.
    plugin._manual_overlay.set_map_open(True)
    plugin._overlay.set_suppressed(True)
    plugin._manual_overlay.show_overlay()
    if plugin._controls is not None:
        plugin._controls.set_manual_filtering(True)
    start_manual_entry_recognition(plugin)


def start_manual_entry_recognition(plugin: MapDetectPlugin) -> None:
    """Schedule a one-shot frame capture to prefill terrain and nightlord on entry."""
    if plugin._manual_entry_recognition or plugin._manual_overlay is None:
        return
    if not plugin.ctx.services.require(CaptureApi).collection_enabled():
        return
    plugin._manual_entry_recognition = True
    plugin._manual_overlay.show_entry_recognizing()
    revision = plugin._manual_revision
    plugin._schedule(150, lambda: plugin._capture_manual_entry(revision))


def capture_manual_entry(plugin: MapDetectPlugin, revision: int, region_key: str) -> None:
    """Request a clean frame for manual entry recognition once popups are closed."""
    if not plugin._manual_filtering or revision != plugin._manual_revision:
        return
    if plugin._manual_overlay is not None and plugin._manual_overlay.map_id_choices_open:
        plugin._schedule(150, lambda: plugin._capture_manual_entry(revision))
        return
    current_region = plugin.ctx.services.require(RegionApi).region(region_key)
    if current_region is None or current_region != plugin._region:
        reset_manual_entry_prompt(plugin)
        return
    plugin._manual_capture_in_progress = True
    assert plugin._manual_overlay is not None
    plugin._manual_overlay.set_capture_hidden(True)
    plugin.ctx.services.require(CaptureApi).request_frame(
        lambda frame: on_manual_entry_frame(plugin, frame, revision, current_region)
    )


def on_manual_entry_frame(
    plugin: MapDetectPlugin, frame: FrameCaptured | None, revision: int, region: QRect
) -> None:
    """Submit the captured entry frame for full-map verification."""
    from nightreign_overlay.plugins.map_detect.plugin import _Job

    if not plugin._manual_filtering or revision != plugin._manual_revision:
        return
    plugin._manual_capture_in_progress = False
    if plugin._manual_overlay is not None:
        plugin._manual_overlay.set_capture_hidden(False)
    if frame is None:
        reset_manual_entry_prompt(plugin)
        return
    image = crop_rgb(frame.image, region)
    if image is None or image.shape[:2] != (region.height(), region.width()):
        reset_manual_entry_prompt(plugin)
        return
    plugin._submit(
        _Job(
            plugin._generation,
            region.getRect(),
            image,
            frame.hdr,
            plugin.config.snapshot(),
            plugin.config.return_topk.value,
            "entry_check",
            frame.captured_at,
            manual_revision=revision,
        )
    )


def exit_manual_filter(plugin: MapDetectPlugin) -> None:
    """Close manual filtering overlays and restore standard map overlay visibility."""
    if not plugin._manual_filtering:
        return
    plugin._generation += 1
    plugin._manual_revision += 1
    plugin._manual_filtering = False
    plugin._stability.reset()
    plugin._invalidate_check_cache()
    plugin._manual_auto_in_flight = False
    finish_manual_entry_recognition(plugin)
    if plugin._manual_overlay is not None:
        plugin._manual_overlay.set_auto_recognizing(None)
        plugin._manual_overlay.close_popup()
        plugin._manual_overlay.hide_overlay()
    if plugin._overlay is not None:
        plugin._overlay.set_suppressed(False)
    if plugin._controls is not None:
        plugin._controls.set_manual_filtering(False)


def on_manual_parameters_changed(plugin: MapDetectPlugin) -> None:
    """Reset POI constraints when the user changes terrain or nightlord."""
    if not plugin._manual_filtering or plugin._manual_overlay is None:
        return
    plugin._manual_revision += 1
    plugin._manual_auto_in_flight = False
    if plugin._manual_entry_recognition:
        finish_manual_entry_recognition(plugin)
    plugin._manual_overlay.clear_poi_choices()
    plugin._manual_overlay.refresh_positions()
    rematch_manual_filter(plugin)


def on_manual_poi_choice(plugin: MapDetectPlugin, pos: Position | NamedPoint, choice: PoiChoice) -> None:
    """Record one explicit POI or named-point constraint and recompute candidates."""
    if not plugin._manual_filtering or plugin._manual_overlay is None:
        return
    explicit = dict(plugin._manual_overlay.explicit_choices)
    explicit[pos] = choice
    plugin._manual_overlay.set_filter_state(explicit, {})
    rematch_manual_filter(plugin)


def rematch_manual_filter(plugin: MapDetectPlugin) -> None:
    """Filter candidate patterns from current constraints and update UI indicators."""
    overlay = plugin._manual_overlay
    catalog = plugin._manual_catalog
    if not plugin._manual_filtering or overlay is None or catalog is None:
        return
    earth_shifting = overlay.earth_shifting
    candidates = catalog.candidates(earth_shifting, overlay.nightlord, overlay.explicit_choices)
    if earth_shifting is None:
        overlay.set_filter_state(overlay.explicit_choices, {})
        overlay.set_candidate_ids([pattern.id for pattern in candidates])
        overlay.show_select_earth_shifting()
        return
    if not candidates:
        plugin._manual_revision += 1
        plugin._manual_auto_in_flight = False
        overlay.clear_poi_choices()
        overlay.refresh_positions()
        overlay.set_candidate_ids(
            [pattern.id for pattern in catalog.candidates(earth_shifting, overlay.nightlord, {})]
        )
        overlay.show_no_match()
        return
    if len(candidates) == 1:
        finish_manual_filter(plugin, candidates, overlay.nightlord)
        return
    inferred = catalog.inferred(
        candidates,
        catalog.filter_positions(earth_shifting, overlay.nightlord),
        overlay.explicit_choices,
    )
    overlay.set_filter_state(overlay.explicit_choices, inferred)
    overlay.set_candidate_ids([pattern.id for pattern in candidates])
    overlay.show_candidate_count(len(candidates), len(candidates) <= MANUAL_APPLY_LIMIT)


def apply_manual_candidates(plugin: MapDetectPlugin, map_id: int | None = None) -> None:
    """Apply either one explicitly chosen map ID or up to MANUAL_APPLY_LIMIT candidates."""
    overlay = plugin._manual_overlay
    catalog = plugin._manual_catalog
    if not plugin._manual_filtering or overlay is None or catalog is None:
        return
    candidates = catalog.candidates(overlay.earth_shifting, overlay.nightlord, overlay.explicit_choices)
    if map_id is not None:
        pattern = next((pattern for pattern in candidates if pattern.id == map_id), None)
        if pattern is not None:
            finish_manual_filter(plugin, [pattern], overlay.nightlord)
    elif overlay.earth_shifting is not None and 0 < len(candidates) <= MANUAL_APPLY_LIMIT:
        finish_manual_filter(plugin, candidates, overlay.nightlord)


def can_auto_recognize_manual_poi(plugin: MapDetectPlugin) -> bool:
    """Return whether single-point POI auto recognition is currently permitted."""
    overlay = plugin._manual_overlay
    return (
        plugin._active
        and plugin._manual_filtering
        and overlay is not None
        and overlay.map_open
        and overlay.earth_shifting is not None
    )


def abort_manual_auto_recognition(plugin: MapDetectPlugin) -> None:
    """Cancel single-point POI auto recognition and restore overlay visibility."""
    plugin._manual_auto_in_flight = False
    plugin._manual_capture_in_progress = False
    if plugin._manual_overlay is not None:
        plugin._manual_overlay.set_capture_hidden(False)
        plugin._manual_overlay.set_auto_recognizing(None)


def request_manual_auto_recognition(plugin: MapDetectPlugin, pos: Position) -> None:
    """Hide the manual overlay briefly and capture a clean frame to classify one POI."""
    if (
        plugin._manual_auto_in_flight
        or not can_auto_recognize_manual_poi(plugin)
        or not plugin.ctx.services.require(CaptureApi).collection_enabled()
    ):
        return
    overlay = plugin._manual_overlay
    assert overlay is not None
    plugin._manual_auto_in_flight = True
    overlay.close_popup()
    overlay.set_auto_recognizing(pos)
    overlay.set_capture_hidden(True)
    revision = plugin._manual_revision
    plugin._schedule(150, lambda: plugin._capture_manual_poi(pos, revision))


def capture_manual_poi(plugin: MapDetectPlugin, pos: Position, revision: int, region_key: str) -> None:
    """Request a screenshot for single-point POI recognition if the region is unchanged."""
    if revision != plugin._manual_revision or not can_auto_recognize_manual_poi(plugin):
        abort_manual_auto_recognition(plugin)
        return
    current_region = plugin.ctx.services.require(RegionApi).region(region_key)
    if current_region is None or plugin._region is None or current_region != plugin._region:
        plugin.ctx.log.debug("Manual POI recognition aborted because the map region changed.")
        plugin._notify_map_failure("map_region_changed")
        abort_manual_auto_recognition(plugin)
        return
    plugin._manual_capture_in_progress = True
    plugin.ctx.services.require(CaptureApi).request_frame(
        lambda frame: on_manual_frame(plugin, frame, pos, revision, current_region)
    )


def on_manual_frame(
    plugin: MapDetectPlugin,
    frame: FrameCaptured | None,
    pos: Position,
    revision: int,
    current_region: QRect,
) -> None:
    """Crop the captured manual-POI frame and submit it to the detector worker."""
    from nightreign_overlay.plugins.map_detect.plugin import _Job

    if revision != plugin._manual_revision:
        return
    plugin._manual_capture_in_progress = False
    overlay = plugin._manual_overlay
    if overlay is not None:
        overlay.set_capture_hidden(False)
    if not can_auto_recognize_manual_poi(plugin):
        abort_manual_auto_recognition(plugin)
        return
    if frame is None:
        if plugin.ctx.services.require(CaptureApi).collection_enabled():
            plugin.ctx.log.debug("Manual POI recognition capture returned no image.")
            plugin._notify_map_failure("map_capture")
        abort_manual_auto_recognition(plugin)
        return
    image = crop_rgb(frame.image, current_region)
    if image is None or image.shape[:2] != (current_region.height(), current_region.width()):
        plugin.ctx.log.debug("Manual POI recognition capture did not match the map region.")
        plugin._notify_map_failure("map_capture")
        abort_manual_auto_recognition(plugin)
        return
    assert overlay is not None
    plugin._submit(
        _Job(
            plugin._generation,
            current_region.getRect(),
            image,
            frame.hdr,
            plugin.config.snapshot(),
            plugin.config.return_topk.value,
            "poi",
            captured_at=frame.captured_at,
            manual_revision=revision,
            poi_position=pos,
            earth_shifting=overlay.earth_shifting,
            nightlord=overlay.nightlord,
        )
    )


def complete_manual_auto_recognition(plugin: MapDetectPlugin, job: _Job, result: MapDetectResult) -> None:
    """Apply the recognized single-point POI type to manual filter constraints."""
    overlay = plugin._manual_overlay
    catalog = plugin._manual_catalog
    if (
        not plugin._manual_filtering
        or job.manual_revision != plugin._manual_revision
        or overlay is None
        or catalog is None
        or job.poi_position is None
    ):
        abort_manual_auto_recognition(plugin)
        return
    ctype = (result.poi_types or {}).get(job.poi_position)
    if ctype is None:
        plugin.ctx.log.debug("Manual POI recognition returned no type for %s.", job.poi_position)
        plugin._notify_map_failure("map_no_match")
        abort_manual_auto_recognition(plugin)
        return
    explicit = dict(overlay.explicit_choices)
    explicit[job.poi_position] = catalog.choice_from_ctype(ctype)
    plugin._manual_auto_in_flight = False
    overlay.set_filter_state(explicit, {})
    rematch_manual_filter(plugin)


def finish_manual_filter(plugin: MapDetectPlugin, patterns: list[MapPattern], nightlord: int | None) -> None:
    """Exit manual filtering and queue overlay rendering for the chosen patterns."""
    from nightreign_overlay.plugins.map_detect.plugin import MatchFlag, _Job

    if plugin._overlay is None or plugin._region is None:
        return
    ordered = sorted(patterns, key=lambda pattern: pattern.id)
    earth_shifting = ordered[0].earth_shifting
    region = QRect(plugin._region)
    exit_manual_filter(plugin)
    plugin._flag = MatchFlag.FALSE
    plugin._last_match = time.monotonic()
    plugin._map_overlay_visible = plugin._current_is_full_map or plugin._force_display
    plugin._overlay.set_map_region(region)
    plugin._overlay.update_ui_state(
        MapOverlayState(
            clear_image=True,
            map_pattern_matching=True,
            opacity=1.0 if plugin._map_overlay_visible else 0.0,
            display_crystal_layout=False,
        )
    )
    plugin._submit(
        _Job(
            plugin._generation,
            region.getRect(),
            np.empty((0, 0, 3), dtype=np.uint8),
            False,
            plugin.config.snapshot(),
            plugin.config.return_topk.value,
            "draw",
            captured_at=time.monotonic(),
            earth_shifting=earth_shifting,
            nightlord=nightlord,
            pattern_ids=tuple(pattern.id for pattern in ordered),
        )
    )


def handle_entry_stage(plugin: MapDetectPlugin, job: _Job, result: MapDetectResult) -> None:
    """Advance entry_check -> entry_terrain -> entry_boss for manual-filter prefill."""
    from nightreign_overlay.plugins.map_detect.plugin import _Job

    if job.stage == "entry_check":
        if not result.is_full_map:
            reset_manual_entry_prompt(plugin)
            return
        if plugin._manual_overlay is not None:
            plugin._manual_overlay.set_map_open(True)
        plugin._submit(
            _Job(
                plugin._generation,
                job.region,
                job.image,
                job.hdr,
                job.settings,
                job.topk,
                "entry_terrain",
                job.captured_at,
                manual_revision=job.manual_revision,
            )
        )
        return

    if job.stage == "entry_terrain":
        if result.earth_shifting is None:
            reset_manual_entry_prompt(plugin)
            return
        if plugin._manual_overlay is not None and plugin._manual_catalog is not None:
            plugin._manual_overlay.set_recognized_parameters(result.earth_shifting, None)
            candidates = plugin._manual_catalog.candidates(
                result.earth_shifting, None, plugin._manual_overlay.explicit_choices
            )
            plugin._manual_overlay.set_candidate_ids([pattern.id for pattern in candidates])
        plugin._submit(
            _Job(
                plugin._generation,
                job.region,
                result.img if result.img is not None else job.image,
                False,
                job.settings,
                job.topk,
                "entry_boss",
                job.captured_at,
                manual_revision=job.manual_revision,
                earth_shifting=result.earth_shifting,
            )
        )
        return

    if plugin._manual_overlay is not None:
        plugin._manual_overlay.set_recognized_parameters(job.earth_shifting, result.nightlord)
        rematch_manual_filter(plugin)
    finish_manual_entry_recognition(plugin)
