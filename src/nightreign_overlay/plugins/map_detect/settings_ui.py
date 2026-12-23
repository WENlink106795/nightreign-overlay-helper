"""Settings panel construction for the map detection plugin."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QWidget
from qfluentwidgets import FluentIcon, PushSettingCard

from nightreign_overlay.plugins.input.api import HotkeyApi, HotkeyBinding
from nightreign_overlay.plugins.map_detect.resources import GAME_VERSIONS
from nightreign_overlay.plugins.region.api import RegionStatus
from nightreign_overlay.ui.components import (
    ConfigChoiceCard,
    ConfigDoubleSpinCard,
    ConfigRangeCard,
    ConfigSwitchCard,
    HotkeySettingCard,
    SettingSection,
    SettingsPanel,
)
from nightreign_overlay.ui.overlay import OverlayManager

if TYPE_CHECKING:
    from nightreign_overlay.plugins.map_detect.plugin import MapDetectPlugin

_ADVANCED_SPIN_SPECS: tuple[tuple[str, str, FluentIcon, int, float, str], ...] = (
    ("full_map_error_threshold", "full_map_error_threshold", FluentIcon.DEVELOPER_TOOLS, 1, 1.0, "{value:g}"),
    (
        "map_stability_change_threshold",
        "map_stability_change_threshold",
        FluentIcon.DEVELOPER_TOOLS,
        1,
        0.5,
        "{value:g}",
    ),
    ("map_stability_duration", "map_stability_duration", FluentIcon.HISTORY, 2, 0.05, "{value:.2f}s"),
    (
        "earth_shifting_ncc_threshold",
        "earth_shifting_ncc_threshold",
        FluentIcon.DEVELOPER_TOOLS,
        3,
        0.01,
        "{value:.3f}",
    ),
    (
        "earth_shifting_error_threshold",
        "earth_shifting_error_threshold",
        FluentIcon.DEVELOPER_TOOLS,
        1,
        1.0,
        "{value:g}",
    ),
    (
        "subicon_template_match_threshold",
        "subicon_template_match_threshold",
        FluentIcon.DEVELOPER_TOOLS,
        3,
        0.001,
        "{value:.3f}",
    ),
    (
        "poi_match_sample_ratio_w_nightlord",
        "poi_match_sample_ratio_w_nightlord",
        FluentIcon.DEVELOPER_TOOLS,
        2,
        0.05,
        "{value:.2f}",
    ),
    (
        "poi_match_sample_ratio_wo_nightlord",
        "poi_match_sample_ratio_wo_nightlord",
        FluentIcon.DEVELOPER_TOOLS,
        2,
        0.05,
        "{value:.2f}",
    ),
)


def _populate_hotkey_cards(
    plugin: MapDetectPlugin,
    basic: SettingSection,
    shortcuts: SettingSection,
    actions: tuple[str, ...],
    region_key: str,
    region_color: str,
) -> None:
    """Attach region calibration to basic settings and all other hotkeys to shortcuts."""
    hotkeys = plugin.ctx.services.require(HotkeyApi)
    for action, callback in plugin._callbacks().items():
        if action not in actions:
            continue
        calibrate = action == "calibrate_region"
        section = basic if calibrate else shortcuts
        section.addCards(
            HotkeySettingCard(
                hotkeys,
                f"{plugin.id}.{action}",
                HotkeyBinding(None),
                FluentIcon.FILTER if action == "manual_filter" else FluentIcon.GLOBE,
                plugin.ctx.tr(f"settings.{action}.title"),
                plugin.ctx.tr(f"settings.{action}.content"),
                actions=[(plugin.ctx.tr("settings.calibrate_region.action"), callback)] if calibrate else [],
                accessories=[RegionStatus(plugin.ctx.services, region_key, region_color)]
                if calibrate
                else [],
            )
        )


def _build_basic_cards(plugin: MapDetectPlugin, basic: SettingSection) -> None:
    """Add display, focus, Top-K, text-width, browser, and game-version cards."""
    force_display = PushSettingCard(
        plugin._force_display_text(),
        FluentIcon.GLOBE,
        plugin.ctx.tr("settings.force_display.title"),
        plugin.ctx.tr("settings.force_display.content"),
    )
    force_display.button.clicked.connect(plugin._toggle_force_display)
    plugin._force_display_text_changed.connect(force_display.button.setText)

    manager = plugin.ctx.services.get(OverlayManager)
    if manager is not None and manager.backend.supports_nonactivating_mouse:
        basic.addCards(
            ConfigSwitchCard(
                plugin.config.keep_game_focus,
                FluentIcon.GLOBE,
                plugin.ctx.tr("settings.keep_game_focus.title"),
                plugin.ctx.tr("settings.keep_game_focus.content"),
            )
        )

    basic.addCards(
        force_display,
        ConfigRangeCard(
            plugin.config.return_topk,
            FluentIcon.GLOBE,
            plugin.ctx.tr("settings.topk.title"),
            plugin.ctx.tr("settings.topk.content"),
        ),
        ConfigRangeCard(
            plugin.config.english_text_width_percent,
            FluentIcon.FONT,
            plugin.ctx.tr("settings.english_text_width.title"),
            plugin.ctx.tr("settings.english_text_width.content"),
            formatter=lambda value: f"{value}%",
        ),
    )

    browse_card = PushSettingCard(
        plugin.ctx.tr("settings.browser.browse"),
        FluentIcon.GLOBE,
        plugin.ctx.tr("settings.browser.card_title"),
    )
    browse_card.button.clicked.connect(plugin._open_browser)
    basic.addCards(browse_card)

    version_card = ConfigChoiceCard(
        plugin.config.game_version,
        [(version, plugin.ctx.tr(f"settings.game_version.{version}")) for version in GAME_VERSIONS],
        FluentIcon.GLOBE,
        plugin.ctx.tr("settings.game_version.title"),
        plugin.ctx.tr("settings.game_version.content"),
    )
    version_card.comboBox.currentIndexChanged.connect(plugin._show_version_restart_hint)
    basic.addCards(version_card)


def _build_advanced_section(plugin: MapDetectPlugin) -> SettingSection:
    """Create the advanced recognition algorithm and threshold section."""
    advanced = SettingSection(plugin.ctx.tr("settings.advanced"))
    advanced.addCards(
        ConfigChoiceCard(
            plugin.config.earth_shifting_algorithm,
            [
                (algorithm, plugin.ctx.tr(f"settings.earth_shifting_algorithm.{algorithm}"))
                for algorithm in plugin.config.earth_shifting_algorithm.option.choices
            ],
            FluentIcon.GLOBE,
            plugin.ctx.tr("settings.earth_shifting_algorithm.title"),
            plugin.ctx.tr("settings.earth_shifting_algorithm.content"),
        ),
        ConfigChoiceCard(
            plugin.config.poi_algorithm,
            [
                (algorithm, plugin.ctx.tr(f"settings.poi_algorithm.{algorithm}"))
                for algorithm in plugin.config.poi_algorithm.option.choices
            ],
            FluentIcon.GLOBE,
            plugin.ctx.tr("settings.poi_algorithm.title"),
            plugin.ctx.tr("settings.poi_algorithm.content"),
        ),
        ConfigRangeCard(
            plugin.config.map_pattern_match_interval,
            FluentIcon.HISTORY,
            plugin.ctx.tr("settings.match_interval.title"),
            plugin.ctx.tr("settings.match_interval.content"),
            formatter=lambda value: f"{value}s",
        ),
    )
    for config_attr, i18n_key, icon, decimals, step, template in _ADVANCED_SPIN_SPECS:
        advanced.addCards(
            ConfigDoubleSpinCard(
                getattr(plugin.config, config_attr),
                icon,
                plugin.ctx.tr(f"settings.{i18n_key}.title"),
                plugin.ctx.tr(f"settings.{i18n_key}.content"),
                decimals=decimals,
                step=step,
                formatter=lambda value, fmt=template: fmt.format(value=value),
            )
        )
    return advanced


def build_map_settings_panel(
    plugin: MapDetectPlugin,
    parent: QWidget,
    *,
    actions: tuple[str, ...],
    region_key: str,
    region_color: str,
) -> QWidget:
    """Assemble the complete map_detect settings panel."""
    panel = SettingsPanel(parent)
    basic = SettingSection(plugin.ctx.tr("settings.basic"))
    shortcuts = SettingSection(plugin.ctx.tr("settings.hotkeys"))
    _populate_hotkey_cards(plugin, basic, shortcuts, actions, region_key, region_color)
    _build_basic_cards(plugin, basic)
    panel.addSection(basic)
    panel.addSection(shortcuts)
    panel.addSection(_build_advanced_section(plugin))
    return panel
