"""Interactive transparent overlay for manually narrowing map candidates."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PIL import Image
from PyQt6.QtCore import QEvent, QPoint, QRect, QSignalBlocker, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QGuiApplication,
    QIcon,
    QImage,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygon,
    QRegion,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListView,
    QMenu,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QVBoxLayout,
    QWidget,
)

from nightreign_overlay.plugins.map_detect.manual_catalog import (
    EMPTY,
    UNSET,
    ManualFilterCatalog,
    NamedPoint,
    PoiChoice,
    Subicon,
)
from nightreign_overlay.plugins.map_detect.map_id_model import MapIdListModel
from nightreign_overlay.plugins.map_detect.map_info import Position
from nightreign_overlay.ui.overlay import OverlayConfig, OverlayManager, OverlayWindow

_COMBO_STYLESHEET = (
    "QComboBox { color: white; background: rgba(53, 69, 87, 235);"
    " border: 1px solid #92bde3; border-radius: 4px; padding: 2px 24px 2px 8px; }"
    "QComboBox:hover { background: rgba(72, 102, 129, 245); }"
    "QComboBox:disabled { color: #a9b3bc; border-color: #687f96; }"
    "QComboBox QAbstractItemView { color: white; background: #354557;"
    " selection-background-color: #486681; }"
)
_APPLY_BUTTON_STYLESHEET = (
    "QPushButton { color: white; background: rgba(53, 69, 87, 235); border: 1px solid #92bde3;"
    " border-radius: 4px; padding: 3px 8px; font-weight: bold; }"
    "QPushButton:hover { background: rgba(72, 102, 129, 245); }"
    "QPushButton:pressed { background: #20344a; }"
)
_MAP_ID_PANEL_STYLESHEET = (
    "QFrame { background: #263442; border: 1px solid #74899f; }"
    "QListView { color: white; background: #263442; border: 0; }"
    "QListView::item { padding: 4px 8px; }"
    "QListView::item:selected { background: #486681; }"
)
_MENU_STYLESHEET = (
    "QMenu { color: white; background: #263442; border: 1px solid #74899f;"
    " font-size: 12px; padding: 3px; }"
    "QMenu::item { padding: 3px 12px; }"
    "QMenu::item:selected { background: #54728e; }"
)
_POPUP_BASE_STYLESHEET = (
    "QFrame { background: #263442; border: 1px solid #74899f; }"
    "QPushButton { color: white; background: #3a4d60; border: 1px solid #687f96; padding: 4px; }"
    "QPushButton:hover { background: #54728e; }"
)
_POPUP_INLINE_EXTRA = (
    "QPushButton[selected=true] { background: #486681; }QPushButton:pressed { background: #20344a; }"
)
_NAVIGATION_KEYS = frozenset(
    {
        Qt.Key.Key_Up,
        Qt.Key.Key_Down,
        Qt.Key.Key_Home,
        Qt.Key.Key_End,
        Qt.Key.Key_PageUp,
        Qt.Key.Key_PageDown,
    }
)


class _FilterCombo(QComboBox):
    """Combo box that can delegate popup display to an inline non-activating panel."""

    choicesRequested = pyqtSignal()
    inline = False
    columns = 1

    def showPopup(self) -> None:
        if not self.isEnabled():
            return
        if self.inline or self.columns > 1:
            self.choicesRequested.emit()
        else:
            super().showPopup()

    def wheelEvent(self, event) -> None:
        if self.columns > 1:
            event.ignore()
        else:
            super().wheelEvent(event)

    def keyPressEvent(self, event) -> None:
        if self.columns > 1 and event.key() in _NAVIGATION_KEYS:
            self.showPopup()
            return
        super().keyPressEvent(event)


class _PointButton(QPushButton):
    """Offset only the content, leaving the border and hit area in place."""

    def paintEvent(self, event: QPaintEvent) -> None:
        option = QStyleOptionButton()
        self.initStyleOption(option)
        painter = QStylePainter(self)
        painter.drawControl(QStyle.ControlElement.CE_PushButtonBevel, option)
        option.rect.translate(0, -1)
        painter.drawControl(QStyle.ControlElement.CE_PushButtonLabel, option)


class _DiamondButton(QPushButton):
    """Use the POI colors with an actual diamond border and hit region."""

    unset = True
    _hovered = False

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def clear_hover_visual(self) -> None:
        """Reset hover styling when popup dismissal swallows the matching leave event."""
        self._hovered = False
        self.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(255, 255, 255, 80) if self.unset else QColor(100, 100, 100, 85))
        painter.setPen(
            QPen(QColor("white") if self._hovered else QColor(0, 0, 0, 210), 2 if self._hovered else 1)
        )
        width, height = self.width() - 1, self.height() - 1
        painter.drawPolygon(
            QPolygon(
                [
                    QPoint(width // 2, 1),
                    QPoint(width - 1, height // 2),
                    QPoint(width // 2, height - 1),
                    QPoint(1, height // 2),
                ]
            )
        )
        painter.setPen(QColor("black") if self.unset else QColor("white"))
        painter.drawText(self.rect().translated(0, -1), Qt.AlignmentFlag.AlignCenter, self.text())


class ManualFilterOverlay(OverlayWindow):
    """Cover the calibrated map region with interactive manual-filter controls."""

    earthShiftingChanged = pyqtSignal(object)
    nightlordChanged = pyqtSignal(object)
    visibilityChanged = pyqtSignal(bool)
    poiChoiceChanged = pyqtSignal(object, object)
    autoRecognizeRequested = pyqtSignal(object)
    applyRequested = pyqtSignal()
    mapIdSelected = pyqtSignal(int)

    def __init__(
        self,
        manager: OverlayManager,
        tr: Callable[..., str],
        earth_shiftings: Sequence[tuple[int, str]],
        nightlords: Sequence[tuple[int, str]],
    ) -> None:
        # OverlayWindow.__init__ calls should_be_visible(), so these flags must exist first.
        self._map_open = False
        self._capture_hidden = False
        config = OverlayConfig("", {"input_mode": "locked"}, lambda *_: None)
        super().__init__(manager, config, tr("manual_filter.title"), QSize(1, 1))
        self._tr = tr
        self.catalog: ManualFilterCatalog | None = None
        self.earth_shifting: int | None = None
        self.nightlord: int | None = None
        self.explicit_choices: dict[Position | NamedPoint, PoiChoice] = {}
        self.inferred_choices: dict[Position | NamedPoint, PoiChoice] = {}
        self.position_buttons: dict[Position, QPushButton] = {}
        self.named_buttons: dict[NamedPoint, QPushButton] = {}
        self.badge_buttons: dict[Position, QPushButton] = {}
        self._visible_positions: set[Position | NamedPoint] = set()
        self._recognizing_pos: Position | None = None
        self._popup: QWidget | None = None
        self._popup_anchor: QWidget | None = None

        self._init_filter_combos(tr, earth_shiftings, nightlords)
        self._init_top_layouts(tr)
        self._init_status_controls(tr)
        self._apply_control_size()

    def _init_filter_combos(
        self,
        tr: Callable[..., str],
        earth_shiftings: Sequence[tuple[int, str]],
        nightlords: Sequence[tuple[int, str]],
    ) -> None:
        """Create terrain, nightlord, and direct map-ID dropdown widgets."""
        self.earth_shifting_combo = _FilterCombo(self)
        self.earth_shifting_combo.setPlaceholderText(tr("manual_filter.unselected"))
        for earth_shifting, name in earth_shiftings:
            self.earth_shifting_combo.addItem(name, earth_shifting)
        self.earth_shifting_combo.setCurrentIndex(-1)
        self.earth_shifting_combo.currentIndexChanged.connect(self._on_earth_shifting_changed)

        self.nightlord_combo = _FilterCombo(self)
        self.nightlord_combo.addItem(tr("manual_filter.all_nightlords"), None)
        for nightlord, name in nightlords:
            self.nightlord_combo.addItem(name, nightlord)
        self.nightlord_combo.currentIndexChanged.connect(self._on_nightlord_changed)

        self.map_id_combo = _FilterCombo(self)
        self.map_id_model = MapIdListModel(self.map_id_combo)
        self.map_id_combo.setModel(self.map_id_model)
        self.map_id_combo.columns = 2
        self.map_id_combo.setPlaceholderText(tr("manual_filter.map_id"))
        self.map_id_combo.setAccessibleName(tr("manual_filter.map_id"))
        self.map_id_combo.setEnabled(False)
        self.map_id_combo.activated.connect(self._map_id_activated)

        self._combos = (self.earth_shifting_combo, self.nightlord_combo, self.map_id_combo)
        for combo in self._combos:
            combo.setStyleSheet(_COMBO_STYLESHEET)
            combo.choicesRequested.connect(lambda combo=combo: self._show_combo_choices(combo))

    def _init_top_layouts(self, tr: Callable[..., str]) -> None:
        """Arrange the top-left filter bars over the transparent map canvas."""
        first_row = QHBoxLayout()
        first_row.setContentsMargins(0, 0, 0, 0)
        first_row.setSpacing(8)
        first_row.addWidget(QLabel(tr("manual_filter.earth_shifting"), self))
        first_row.addWidget(self.earth_shifting_combo)
        first_row.addWidget(QLabel(tr("manual_filter.nightlord"), self))
        first_row.addWidget(self.nightlord_combo)
        first_row.addStretch(1)

        map_id_row = QHBoxLayout()
        map_id_row.setContentsMargins(0, 0, 0, 0)
        map_id_row.setSpacing(8)
        map_id_row.addWidget(QLabel(tr("manual_filter.or_select_directly"), self))
        map_id_row.addWidget(self.map_id_combo)
        map_id_row.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 6, 6)
        layout.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.addLayout(first_row)
        layout.addLayout(map_id_row)
        layout.addStretch(1)

    def _init_status_controls(self, tr: Callable[..., str]) -> None:
        """Create bottom-right candidate count, hint, and apply-now controls."""
        self.status_label = QLabel("", self)
        self.status_label.hide()
        self.filter_hint = QLabel(tr("manual_filter.filter_hint"), self)
        self.filter_hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.filter_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.filter_hint.setStyleSheet("color: #e5edf5; background: rgba(0, 0, 0, 150); padding: 3px;")
        self.filter_hint.hide()
        self.apply_button = QPushButton(tr("manual_filter.apply_now"), self)
        self.apply_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.apply_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_button.setStyleSheet(_APPLY_BUTTON_STYLESHEET)
        self.apply_button.clicked.connect(lambda _checked=False: self.applyRequested.emit())
        self.apply_button.hide()

    # Catalog and filter state ------------------------------------------------------------------

    def set_catalog(self, catalog: ManualFilterCatalog) -> None:
        """Bind the POI/boss/castle catalog and create map-pinned point buttons once."""
        if self.catalog is catalog:
            return
        self.catalog = catalog
        for pos in catalog.all_positions():
            self.position_buttons[pos] = self._create_point_button(
                _PointButton, lambda _checked=False, p=pos: self._show_base_popup(p)
            )
            self.badge_buttons[pos] = self._create_point_button(
                _PointButton, lambda _checked=False, p=pos: self._show_badge_popup(p)
            )
        for point in catalog.named_positions():
            cls = _DiamondButton if point.kind == "boss" else _PointButton
            self.named_buttons[point] = self._create_point_button(
                cls, lambda _checked=False, p=point: self._show_named_popup(p)
            )
        self._layout_position_buttons()

    def _create_point_button(
        self, button_cls: type[QPushButton], on_click: Callable[..., None]
    ) -> QPushButton:
        button = button_cls("+", self)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(on_click)
        button.hide()
        return button

    def reset_selection(self) -> None:
        """Restore entry defaults without treating the reset as user input."""
        earth_blocker = QSignalBlocker(self.earth_shifting_combo)
        nightlord_blocker = QSignalBlocker(self.nightlord_combo)
        # Force the placeholder state on every entry, even when a previous session left a terrain.
        self.earth_shifting_combo.setCurrentIndex(-1)
        self.earth_shifting_combo.setPlaceholderText(self._tr("manual_filter.unselected"))
        self.nightlord_combo.setCurrentIndex(0)
        self.earth_shifting = None
        self.nightlord = None
        del earth_blocker, nightlord_blocker
        self.clear_poi_choices()
        self.refresh_positions()
        self.show_select_earth_shifting()

    def set_recognized_parameters(self, earth_shifting: int | None, nightlord: int | None) -> None:
        """Apply auto-recognized terrain and nightlord without emitting user-change signals."""
        earth_blocker = QSignalBlocker(self.earth_shifting_combo)
        nightlord_blocker = QSignalBlocker(self.nightlord_combo)
        earth_index = self.earth_shifting_combo.findData(earth_shifting)
        self.earth_shifting_combo.setCurrentIndex(earth_index if earth_index >= 0 else -1)
        nightlord_index = self.nightlord_combo.findData(nightlord)
        self.nightlord_combo.setCurrentIndex(nightlord_index if nightlord_index >= 0 else 0)
        self.earth_shifting = earth_shifting
        self.nightlord = nightlord
        del earth_blocker, nightlord_blocker
        self.refresh_positions()

    def clear_poi_choices(self) -> None:
        """Clear explicit and inferred POI choices and hide any active popup."""
        self.explicit_choices.clear()
        self.inferred_choices.clear()
        self._recognizing_pos = None
        self.clear_status()
        self.close_popup()
        self._refresh_buttons()

    def set_filter_state(
        self,
        explicit: dict[Position | NamedPoint, PoiChoice],
        inferred: dict[Position | NamedPoint, PoiChoice],
    ) -> None:
        """Update displayed explicit and inferred choices and repaint point controls."""
        self.explicit_choices = dict(explicit)
        self.inferred_choices = dict(inferred)
        self._recognizing_pos = None
        self._refresh_buttons()

    def set_candidate_ids(self, map_ids: Sequence[int]) -> None:
        """Populate the direct map-ID selector with currently matching candidates."""
        if self._popup_anchor is self.map_id_combo:
            self.close_popup()
        self.map_id_model.set_ids(map_ids)
        self.map_id_combo.setCurrentIndex(-1)
        self.map_id_combo.setEnabled(self.map_id_combo.count() > 0)

    def _map_id_activated(self, index: int) -> None:
        map_id = self.map_id_combo.itemData(index)
        if map_id is not None:
            self.mapIdSelected.emit(int(map_id))

    def refresh_positions(self) -> None:
        """Recompute visible filter points for the selected terrain and nightlord."""
        if self.catalog is None or self.earth_shifting is None:
            self._visible_positions = set()
        else:
            self._visible_positions = set(self.catalog.filter_positions(self.earth_shifting, self.nightlord))
        self._refresh_buttons()

    def set_auto_recognizing(self, pos: Position | None) -> None:
        """Mark ``pos`` as currently running single-point auto recognition."""
        self._recognizing_pos = pos
        self._refresh_buttons()

    def show_select_earth_shifting(self) -> None:
        self._show_status(self._tr("manual_filter.select_earth_shifting"), "#ff4242")

    def show_entry_recognizing(self) -> None:
        self._show_status(self._tr("manual_filter.recognizing_entry"), "white")

    def show_candidate_count(self, count: int, can_apply: bool = False) -> None:
        self._show_status(
            self._tr("manual_filter.remaining_candidates", count=count), "white", can_apply, show_hint=True
        )

    def show_no_match(self) -> None:
        self._show_status(self._tr("manual_filter.no_match"), "#ff4242")

    def _show_status(
        self, text: str, color: str, can_apply: bool = False, *, show_hint: bool = False
    ) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"color: {color}; background: rgba(0, 0, 0, 150); padding: 3px; font-weight: bold;"
        )
        self.status_label.show()
        self.status_label.raise_()
        self.filter_hint.setVisible(show_hint)
        self.filter_hint.raise_()
        self.apply_button.setVisible(can_apply)
        self.apply_button.raise_()
        self._layout_status()

    def clear_status(self) -> None:
        self.status_label.hide()
        self.filter_hint.hide()
        self.apply_button.hide()

    # Visibility --------------------------------------------------------------------------------

    def set_map_open(self, open_: bool) -> None:
        """Temporarily hide with the map while retaining the current choices."""
        if open_ == self._map_open:
            return
        self._map_open = open_
        self.update_visibility()
        self.visibilityChanged.emit(self.should_be_visible())

    @property
    def map_open(self) -> bool:
        return self._map_open

    def set_capture_hidden(self, hidden: bool) -> None:
        if hidden == self._capture_hidden:
            return
        self._capture_hidden = hidden
        self.update_visibility()
        self.visibilityChanged.emit(self.should_be_visible())

    def should_be_visible(self) -> bool:
        return self._map_open and not self._capture_hidden and super().should_be_visible()

    @property
    def inline_choices_open(self) -> bool:
        return self._keep_game_focus and self._popup is not None

    @property
    def map_id_choices_open(self) -> bool:
        return self._popup_anchor is self.map_id_combo

    def set_keep_game_focus(self, enabled: bool) -> None:
        """Toggle between non-activating inline choice panels and native Qt popups."""
        self.close_popup()
        super().set_keep_game_focus(enabled)
        for combo in self._combos:
            if combo.inline != self._keep_game_focus:
                combo.hidePopup()
                combo.inline = self._keep_game_focus
                combo.setFocusPolicy(Qt.FocusPolicy.NoFocus if combo.inline else Qt.FocusPolicy.WheelFocus)

    def hideEvent(self, event) -> None:
        if self._keep_game_focus or self.map_id_choices_open:
            self.close_popup()
        super().hideEvent(event)

    # Choices and popup --------------------------------------------------------------------------

    def _show_combo_choices(self, combo: _FilterCombo) -> None:
        if combo is self.map_id_combo:
            self._show_map_id_choices()
            return
        options = [
            (combo.itemText(idx), None, lambda selected_idx=idx: combo.setCurrentIndex(selected_idx))
            for idx in range(combo.count())
        ]
        self._show_popup(combo, options, columns=combo.columns, selected=combo.currentIndex())

    def _show_map_id_choices(self) -> None:
        """Display the scrollable list view for direct map-ID selection."""
        self.close_popup()
        if not self.map_id_combo.count():
            return
        contents = QFrame()
        contents.setStyleSheet(_MAP_ID_PANEL_STYLESHEET)
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(1, 1, 1, 1)
        view = QListView(contents)
        view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        view.setModel(self.map_id_model)
        view.setMinimumWidth(max(120, self.map_id_combo.width()))
        view.setFixedHeight(min(320, max(1, self.map_id_combo.count()) * 24 + 2))
        view.setCurrentIndex(self.map_id_model.index(self.map_id_combo.currentIndex(), 0))
        view.clicked.connect(
            lambda index: self._popup_choice(
                lambda: self.mapIdSelected.emit(int(index.data(Qt.ItemDataRole.UserRole)))
            )
        )
        layout.addWidget(view)
        self._popup_anchor = self.map_id_combo
        self._show_scroll_panel(contents, self.map_id_combo, inline=self._keep_game_focus)

    def _named_choice_label(self, ctype: int) -> str:
        assert self.catalog is not None
        return (self.catalog.info.get_name(ctype) or str(ctype)) if ctype else self._tr("manual_filter.empty")

    def _show_named_popup(self, point: NamedPoint) -> None:
        """Open boss/castle choices as either an inline panel or a QMenu."""
        if self.catalog is None or self.earth_shifting is None:
            return
        choices = self.catalog.named_options(
            self.earth_shifting, self.nightlord, self.explicit_choices, point
        )
        if self._keep_game_focus:
            current = self._display_choice(point)
            selected = choices.index(current.base) if current and current.base in choices else -1
            options = [
                (
                    self._named_choice_label(ctype),
                    None,
                    lambda value=ctype: self.poiChoiceChanged.emit(point, PoiChoice(value, None)),
                )
                for ctype in choices
            ]
            self._show_popup(self.named_buttons[point], options, columns=1, selected=selected)
            return
        self._show_named_menu(point, choices)

    def _show_named_menu(self, point: NamedPoint, choices: list[int]) -> None:
        self.close_popup()
        menu = QMenu(self)
        menu.setStyleSheet(_MENU_STYLESHEET)
        for ctype in choices:
            action = menu.addAction(self._named_choice_label(ctype))
            action.triggered.connect(
                lambda _checked=False, value=ctype: self._popup_choice(
                    lambda: self.poiChoiceChanged.emit(point, PoiChoice(value, None))
                )
            )
        self._popup = menu
        self._popup_anchor = self.named_buttons[point]
        menu.aboutToHide.connect(self._clear_popup_hover)
        menu.popup(self._popup_anchor.mapToGlobal(QPoint(0, self._popup_anchor.height())))

    def _show_base_popup(self, pos: Position) -> None:
        if self.catalog is None or self.earth_shifting is None or pos == self._recognizing_pos:
            return
        options: list[tuple[str | None, Image.Image | None, Callable[[], None]]] = [
            (
                self._tr("manual_filter.auto_recognize"),
                None,
                lambda: self.autoRecognizeRequested.emit(pos),
            )
        ]
        for base in self.catalog.base_options(
            self.earth_shifting, self.nightlord, self.explicit_choices, pos
        ):
            if base == EMPTY:
                options.append((self._tr("manual_filter.empty"), None, lambda: self._choose_base(pos, EMPTY)))
            else:
                options.append(
                    (
                        None,
                        self.catalog.base_image(base),
                        lambda selected=base: self._choose_base(pos, selected),
                    )
                )
        self._show_popup(self.position_buttons[pos], options)

    def _show_badge_popup(self, pos: Position) -> None:
        if self.catalog is None or self.earth_shifting is None:
            return
        displayed = self._display_choice(pos)
        if displayed is None or displayed.base == EMPTY:
            return
        options: list[tuple[str | None, Image.Image | None, Callable[[], None]]] = []
        for subicon in self.catalog.subicon_options(
            self.earth_shifting, self.nightlord, self.explicit_choices, pos, displayed.base
        ):
            if subicon is None:
                options.append((self._tr("manual_filter.empty"), None, lambda: self._choose_badge(pos, None)))
            else:
                options.append(
                    (
                        None,
                        self.catalog.subicon_image(subicon),
                        lambda selected=subicon: self._choose_badge(pos, selected),
                    )
                )
        self._show_popup(self.badge_buttons[pos], options)

    def _choose_base(self, pos: Position, base: int) -> None:
        self.poiChoiceChanged.emit(pos, PoiChoice(base, None if base == EMPTY else UNSET))

    def _choose_badge(self, pos: Position, subicon: Subicon) -> None:
        displayed = self._display_choice(pos)
        if displayed is not None:
            self.poiChoiceChanged.emit(pos, PoiChoice(displayed.base, subicon))

    def _create_popup_button(
        self,
        popup: QFrame,
        text: str | None,
        image: Image.Image | None,
        callback: Callable[[], None],
        *,
        is_list_item: bool,
        is_selected: bool,
    ) -> QPushButton:
        button = QPushButton(text or "", popup)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if is_list_item:
            button.setProperty("selected", is_selected)
            button.setMinimumHeight(24)
        else:
            button.setFixedSize(80 if text else 42, 42)
        if image is not None:
            button.setIcon(QIcon(_pil_pixmap(image)))
            button.setIconSize(QSize(34, 34))
        button.clicked.connect(lambda _checked=False, cb=callback: self._popup_choice(cb))
        return button

    def _show_popup(
        self,
        anchor: QWidget,
        options: list[tuple[str | None, Image.Image | None, Callable[[], None]]],
        *,
        columns: int = 4,
        selected: int = -1,
        scrollable: bool = False,
    ) -> None:
        """Render a grid of choice buttons attached to ``anchor``."""
        self.close_popup()
        if not options:
            return
        inline = self._keep_game_focus
        popup = QFrame() if inline or scrollable else QFrame(None, Qt.WindowType.Popup)
        popup.setStyleSheet(_POPUP_BASE_STYLESHEET + (_POPUP_INLINE_EXTRA if inline else ""))
        grid = QGridLayout(popup)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setSpacing(4)
        is_list_item = scrollable or (inline and columns == 1)
        for index, (text, image, callback) in enumerate(options):
            button = self._create_popup_button(
                popup,
                text,
                image,
                callback,
                is_list_item=is_list_item,
                is_selected=(index == selected),
            )
            grid.addWidget(button, index // columns, index % columns)
        popup.adjustSize()
        self._popup_anchor = anchor
        if inline or scrollable:
            self._show_scroll_panel(popup, anchor, inline=inline)
            return
        popup.move(anchor.mapToGlobal(QPoint(0, anchor.height())))
        self._popup = popup
        popup.installEventFilter(self)
        popup.show()

    def _show_scroll_panel(self, contents: QWidget, anchor: QWidget, *, inline: bool) -> None:
        """Wrap ``contents`` in a bounded scroll area anchored within overlay bounds."""
        panel = QScrollArea(self)
        if not inline:
            panel.setWindowFlags(Qt.WindowType.Popup)
        panel.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        panel.setWidget(contents)
        panel.setStyleSheet("QScrollArea { background: #263442; border: 0; }")
        size = contents.size()
        bar = panel.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        top = anchor.mapTo(self, QPoint())
        below = top.y() + anchor.height()
        height_limit = max(1, top.y(), self.height() - below)
        width = min(size.width() + (bar if size.height() > height_limit else 0), self.width())
        height = min(size.height() + (bar if size.width() > width else 0), height_limit)
        panel.setFixedSize(width, height)
        x_pos = max(0, min(top.x(), self.width() - width))
        y_pos = below if below + height <= self.height() else max(0, top.y() - height)
        self._popup = panel
        QApplication.instance().installEventFilter(self)
        if inline:
            panel.move(x_pos, y_pos)
            panel.raise_()
        else:
            panel.move(self.mapToGlobal(QPoint(x_pos, y_pos)))
        panel.show()

    def _popup_choice(self, callback: Callable[[], None]) -> None:
        self.close_popup()
        callback()

    def _dismiss_inline_popup_on_press(self, popup: QWidget, watched: object, event: QEvent) -> bool | None:
        """Close an inline/map-ID panel when the user clicks outside its bounds."""
        if event.type() != QEvent.Type.MouseButtonPress or not isinstance(watched, QWidget):
            return None
        inside = popup.rect().contains(popup.mapFromGlobal(event.globalPosition().toPoint()))
        in_popup = watched is popup or popup.isAncestorOf(watched)
        if inside and in_popup:
            return None
        self.close_popup()
        return in_popup or watched is self or self.isAncestorOf(watched)

    def eventFilter(self, watched, event) -> bool:
        """Dismiss inline panels on outside clicks and clear stale hover on popup hide."""
        popup = self._popup
        if popup is not None and (self.inline_choices_open or self.map_id_choices_open):
            consumed = self._dismiss_inline_popup_on_press(popup, watched, event)
            if consumed is not None:
                return consumed
            if watched is popup and event.type() == QEvent.Type.Hide:
                self._forget_popup()
        if watched is self._popup and event.type() == QEvent.Type.Hide:
            self._clear_popup_hover()
        return super().eventFilter(watched, event)

    def _clear_popup_hover(self) -> None:
        anchor = self._popup_anchor
        if isinstance(anchor, _DiamondButton):
            anchor.clear_hover_visual()
        if isinstance(anchor, QComboBox):
            anchor.hidePopup()
        elif isinstance(anchor, QPushButton):
            anchor.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
            anchor.setDown(False)
            anchor.style().unpolish(anchor)
            anchor.style().polish(anchor)
            anchor.update()
        self._popup_anchor = None

    def _forget_popup(self) -> QWidget | None:
        if self.inline_choices_open or self.map_id_choices_open:
            QApplication.instance().removeEventFilter(self)
        self._clear_popup_hover()
        popup, self._popup = self._popup, None
        if popup is not None:
            popup.deleteLater()
        return popup

    def close_popup(self) -> None:
        """Close and schedule deletion of the active choice popup, if any."""
        popup = self._forget_popup()
        if popup is not None:
            popup.close()

    # Rendering and geometry --------------------------------------------------------------------

    def _display_choice(self, pos: Position | NamedPoint) -> PoiChoice | None:
        return self.inferred_choices.get(pos, self.explicit_choices.get(pos))

    def _refresh_badge_button(self, pos: Position, choice: PoiChoice | None) -> None:
        """Update the corner attribute/condition badge button next to a POI button."""
        badge = self.badge_buttons[pos]
        show_badge = False
        if choice is not None and choice.base != EMPTY and self.earth_shifting is not None:
            assert self.catalog is not None
            options = self.catalog.subicon_options(
                self.earth_shifting, self.nightlord, self.explicit_choices, pos, choice.base
            )
            show_badge = any(subicon is not None for subicon in options)
        badge.setVisible(show_badge)
        if not show_badge or choice is None:
            return
        badge.setIcon(QIcon())
        badge.setText("+")
        badge.setStyleSheet(_choice_style(choice.subicon is UNSET))
        if choice.subicon is None:
            badge.setText("")
        elif choice.subicon is not UNSET:
            assert self.catalog is not None
            badge.setText("")
            badge.setIcon(QIcon(_pil_pixmap(self.catalog.subicon_image(choice.subicon))))
            badge.setIconSize(badge.size() - QSize(2, 2))
        badge.raise_()

    def _refresh_position_button(self, pos: Position, button: QPushButton) -> None:
        visible = pos in self._visible_positions
        button.setVisible(visible)
        if not visible:
            self.badge_buttons[pos].hide()
            return
        recognizing = pos == self._recognizing_pos
        choice = self._display_choice(pos)
        button.setEnabled(not recognizing)
        button.setIcon(QIcon())
        button.setText("…" if recognizing else "+" if choice is None else "")
        button.setStyleSheet(_choice_style(choice is None))
        if choice is not None and choice.base != EMPTY:
            assert self.catalog is not None
            button.setIcon(QIcon(_pil_pixmap(self.catalog.base_image(choice.base))))
            button.setIconSize(button.size() - QSize(4, 4))
        self._refresh_badge_button(pos, choice)

    def _refresh_named_button(self, point: NamedPoint, button: QPushButton) -> None:
        assert self.catalog is not None
        button.setVisible(point in self._visible_positions)
        choice = self._display_choice(point)
        button.setText("+" if choice is None else "✓")
        button.setStyleSheet(_choice_style(choice is None))
        if isinstance(button, _DiamondButton):
            button.unset = choice is None
            button.update()
        name = self.catalog.info.get_name(choice.base) if choice and choice.base else ""
        button.setToolTip(name or "")
        button.raise_()

    def _refresh_buttons(self) -> None:
        if self.catalog is None:
            return
        for pos, button in self.position_buttons.items():
            self._refresh_position_button(pos, button)
        for point, button in self.named_buttons.items():
            self._refresh_named_button(point, button)
        self.status_label.raise_()
        self.filter_hint.raise_()
        self.apply_button.raise_()

    def _apply_control_size(self) -> None:
        scale = max(0.1, self.width() / 750)
        height = max(1, round(35 * scale))
        font = self.font()
        font.setPixelSize(max(1, round(16 * scale)))
        for label in self.findChildren(QLabel):
            label.setFont(font)
        self.apply_button.setFont(font)
        for combo in (self.earth_shifting_combo, self.nightlord_combo):
            combo.setFont(font)
            content_width = max(
                (combo.fontMetrics().horizontalAdvance(combo.itemText(i)) for i in range(combo.count())),
                default=0,
            )
            combo.setFixedSize(max(round(216 * scale), content_width + round(58 * scale)), height)
        self.map_id_combo.setFont(font)
        self.map_id_combo.setFixedSize(
            max(
                round(120 * scale),
                self.map_id_combo.fontMetrics().horizontalAdvance(self.map_id_combo.placeholderText())
                + round(40 * scale),
            ),
            height,
        )
        self._layout_position_buttons()
        self._layout_status()

    def _layout_named_buttons(self, scale: float, diameter: int) -> None:
        """Position boss diamonds and castle squares, stacking rooftop/basement above/below castle."""
        for point, button in self.named_buttons.items():
            size = max(1, round(diameter * (1.0 if point.kind == "boss" else 1.2)))
            cx, cy = (round(value * scale) for value in point.pos)
            left = cx - size // 2 - (round(size / 2) if point.kind == "castle" else 0)
            button.setGeometry(left, cy - size // 2, size, size)
            if point.kind == "boss":
                button.setMask(_diamond_region(size))

        # Rooftop/basement points share the castle's neighborhood; stack against the relocated castle.
        for point, castle in self.named_buttons.items():
            if point.kind != "castle":
                continue
            rect = castle.geometry()
            for pos, above in (((328, 409), True), ((355, 409), False)):
                boss = self.named_buttons.get(NamedPoint("boss", pos))
                if boss is None:
                    continue
                boss.move(
                    rect.x() + (rect.width() - boss.width()) // 2,
                    rect.y() - boss.height() if above else rect.y() + rect.height(),
                )

    def _layout_position_buttons(self) -> None:
        scale = max(0.1, self.width() / 750)
        diameter = max(9, round(38 * scale))
        badge_size = max(7, round(18 * scale))
        badge_offset = max(1, round(3 * scale))
        for pos, button in self.position_buttons.items():
            cx, cy = round(pos[0] * scale), round(pos[1] * scale)
            button.setGeometry(cx - diameter // 2, cy - diameter // 2, diameter, diameter)
            self.badge_buttons[pos].setGeometry(
                cx + diameter // 2 - badge_size + badge_offset,
                cy + diameter // 2 - badge_size + badge_offset,
                badge_size,
                badge_size,
            )
        self._layout_named_buttons(scale, diameter)

    def _layout_status(self) -> None:
        self.status_label.adjustSize()
        scale = max(0.1, self.width() / 750)
        margin = max(4, round(8 * scale))
        x_pos = max(0, self.width() - self.status_label.width() - margin)
        y_pos = max(0, self.height() - self.status_label.height() - margin)
        self.status_label.move(x_pos, y_pos)
        self.filter_hint.setWordWrap(False)
        hint_size = self.filter_hint.sizeHint()
        hint_width = min(hint_size.width(), max(1, self.width() - 2 * margin))
        wrap_hint = hint_width < hint_size.width()
        self.filter_hint.setWordWrap(wrap_hint)
        hint_height = self.filter_hint.heightForWidth(hint_width) if wrap_hint else hint_size.height()
        self.filter_hint.setGeometry(
            self.width() - margin - hint_width, max(0, y_pos - hint_height - 2), hint_width, hint_height
        )
        self.apply_button.adjustSize()
        self.apply_button.setFixedHeight(self.status_label.height())
        self.apply_button.move(
            max(0, x_pos - self.apply_button.width() - round(6 * scale)),
            y_pos,
        )

    def _on_earth_shifting_changed(self, index: int) -> None:
        earth_shifting = self.earth_shifting_combo.itemData(index)
        if earth_shifting == self.earth_shifting:
            return
        self.earth_shifting = earth_shifting
        self.clear_status()
        self.earthShiftingChanged.emit(earth_shifting)

    def _on_nightlord_changed(self, index: int) -> None:
        nightlord = self.nightlord_combo.itemData(index)
        if nightlord == self.nightlord:
            return
        self.nightlord = nightlord
        self.clear_status()
        self.nightlordChanged.emit(nightlord)

    def set_map_region(self, rect: QRect) -> None:
        """Match the calibrated map region's device-pixel coordinates."""
        screen = next(
            (
                candidate
                for candidate in QGuiApplication.screens()
                if 0
                <= (rect.x() - candidate.geometry().x()) / candidate.devicePixelRatio()
                < candidate.geometry().width()
                and 0
                <= (rect.y() - candidate.geometry().y()) / candidate.devicePixelRatio()
                < candidate.geometry().height()
            ),
            QGuiApplication.primaryScreen(),
        )
        ratio = screen.devicePixelRatio() if screen is not None else 1.0
        size = QSize(max(1, int(rect.width() / ratio)), max(1, int(rect.height() / ratio)))
        if (self.inline_choices_open or self.map_id_choices_open) and size != self.base_size:
            self.close_popup()
        origin = screen.geometry().topLeft() if screen is not None else QPoint()
        self.set_base_size(size)
        self._apply_control_size()
        self._move_to(
            QPoint(
                origin.x() + int((rect.x() - origin.x()) / ratio),
                origin.y() + int((rect.y() - origin.y()) / ratio),
            )
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        """Keep the full-window background transparent in every presentation mode."""

    def dispose(self) -> None:
        self.close_popup()
        super().dispose()


def _diamond_region(size: int) -> QRegion:
    """Build a diamond-shaped hit mask matching ``_DiamondButton``."""
    return QRegion(
        QPolygon(
            [
                QPoint(size // 2, 0),
                QPoint(size - 1, size // 2),
                QPoint(size // 2, size - 1),
                QPoint(0, size // 2),
            ]
        )
    )


def _pil_pixmap(image: Image.Image) -> QPixmap:
    """Convert a PIL image to an owned QPixmap for button icons."""
    rgba = image.convert("RGBA")
    data = rgba.tobytes("raw", "RGBA")
    return QPixmap.fromImage(QImage(data, rgba.width, rgba.height, QImage.Format.Format_RGBA8888).copy())


def _choice_style(unset: bool) -> str:
    """Return POI point button stylesheet for unset vs. selected/inferred state."""
    background = "rgba(255, 255, 255, 80)" if unset else "rgba(100, 100, 100, 85)"
    color = "black" if unset else "white"
    return (
        f"QPushButton {{ background: {background}; color: {color}; border: 1px solid rgba(0,0,0,210);"
        " border-radius: 0; font-weight: bold; padding: 0; }"
        "QPushButton:hover { border: 2px solid white; }"
        "QPushButton:disabled { color: white; background: rgba(90,90,90,95); }"
    )
