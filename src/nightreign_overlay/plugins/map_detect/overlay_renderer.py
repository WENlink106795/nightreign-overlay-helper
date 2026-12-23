"""Map pattern overlay renderer with static lookup tables and lazy icon fetching."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from PIL import Image

from nightreign_overlay.core.log import get_logger
from nightreign_overlay.plugins.map_detect.map_info import (
    DEMON_MERCHANT_TYPE,
    Construct,
    MapInfo,
    MapPattern,
    Position,
)

if TYPE_CHECKING:
    from nightreign_overlay.plugins.map_detect.detector import MapPatternMatchResult

log = get_logger(__name__)

# (pattern ID, construction type): these points are not drawn as event locations.
HIDDEN_EVENT_POINTS: frozenset[tuple[int, int]] = frozenset({(252, 21500), (1140, 20000)})

# Static field-boss category lookup tables (module-level frozensets avoid per-draw allocations).
BOSS1_CTYPES: frozenset[int] = frozenset(
    {
        46510,
        46570,
        46590,
        46620,
        46650,
        46690,
        46710,
        46720,
        46770,
        46810,
        46820,
        46860,
        46880,
        46910,
        46950,
        45510,
        46550,
    }
)
BOSS2_CTYPES: frozenset[int] = frozenset(
    {
        46520,
        46530,
        46540,
        46560,
        46630,
        46640,
        46660,
        46670,
        46680,
        46740,
        46870,
        46580,
    }
)

_TGH_CASTLE_TYPES: frozenset[int] = frozenset({53580, 53590, 53670, 53680})
_SEWER_536_TYPES: frozenset[int] = frozenset({53700, 53710, 53720})
_SEWER_535_TYPES: frozenset[int] = frozenset({53600, 53610})
_MAGE_TOWER_POI_KEYS: frozenset[int] = frozenset({40, 511})
_LANDMARK_POI_KEYS: frozenset[int] = frozenset({30, 32, 34, 38, 500, 501, 524, 525})
_FLASK_POI_KEYS: frozenset[int] = frozenset({510, 41})

# Great Hollow Divine Tower floor boss position index -> (corner, floor_number).
_TGH_FLOOR_BOSS_POS_INDEX: dict[int, tuple[str, int]] = {
    1111: ("RB", 1),
    1112: ("RB", 2),
    1113: ("RB", 3),
    1114: ("LT", 1),
    1115: ("LT", 2),
    1116: ("LT", 3),
}

_ROTREW_BASE_POSITIONS: dict[int, Position] = {
    1046300590: (477, 583),
    1057300590: (600, 452),
    1047300590: (423, 500),
}

_OUTLINE_COLOR = (0, 0, 0, 255)
_IN_CIRCLE_COLOR = (200, 255, 200, 255)
_OUT_CIRCLE_COLOR = (255, 200, 200, 255)
_WHITE = (255, 255, 255, 255)
_YELLOW = (255, 255, 0, 255)
_DAY_BOSS_COLOR = (210, 210, 255, 255)


@dataclass(frozen=True)
class OverlayRenderEnv:
    """Static lookup data and drawing callbacks injected by MapDetector."""

    info: MapInfo
    tr: Callable[..., str]
    treasure_positions: dict[tuple[int, int], tuple[Position, ...]]
    open_icon: Callable[[str, tuple[int, int]], Image.Image]
    draw_icon_fn: Callable[[Image.Image, Position, Image.Image], None]
    draw_text_fn: Callable[..., None]
    poi_key_fn: Callable[[MapInfo, int], int | None]


def _has_prefix(ctype: int, *prefixes: str) -> bool:
    """Return whether decimal representation of ``ctype`` starts with any prefix."""
    return str(ctype).startswith(prefixes)


def _underground_label(name: str, is_underground: bool) -> str:
    """Prepend a downward arrow for underground constructs."""
    return f"↓{name}" if is_underground else name


@dataclass
class _OverlayContext:
    """Per-render drawing state, scaled dimensions, and lazy icon lookup."""

    env: OverlayRenderEnv
    draw_size: tuple[int, int]
    day2_lefttop: bool
    icons: list[tuple[Position, Image.Image]] = field(default_factory=list)
    texts: list[tuple] = field(default_factory=list)
    _loaded_icons: dict[tuple[str, tuple[int, int]], Image.Image] = field(default_factory=dict)

    @property
    def info(self) -> MapInfo:
        return self.env.info

    @property
    def tr(self) -> Callable[..., str]:
        return self.env.tr

    def scale_int(self, value: int | float) -> int:
        """Scale a 750-reference scalar to ``draw_size``."""
        return int(value * self.draw_size[0] / 750)

    def scale_pos(self, pos: Position) -> Position:
        """Scale a 750-reference ``(x, y)`` coordinate to ``draw_size``."""
        return (
            int(pos[0] * self.draw_size[0] / 750),
            int(pos[1] * self.draw_size[1] / 750),
        )

    def icon(self, path: str, base_size: tuple[int, int]) -> Image.Image:
        """Fetch an icon scaled to ``draw_size`` once per render."""
        key = (path, base_size)
        cached = self._loaded_icons.get(key)
        if cached is None:
            cached = self.env.open_icon(path, self.scale_pos(base_size))
            self._loaded_icons[key] = cached
        return cached

    def name(self, ctype: int) -> str:
        """Look up localized construct name or fall back to its numeric ID."""
        return self.info.get_name(ctype) or str(ctype)

    @property
    def font_large(self) -> int:
        return self.scale_int(16)

    @property
    def font_small(self) -> int:
        return self.scale_int(14)

    @property
    def outline_w(self) -> int:
        return max(1, self.scale_int(2))

    def event_text(self, pattern: MapPattern) -> str | None:
        """Format the special-event title for ``pattern``, or ``None`` if absent."""
        flag, value = pattern.event_flag, pattern.event_value
        if flag == 0:
            return None
        flag_name = self.name(flag)
        if flag in (7705, 7725):
            return f"{flag_name} {self.name(value)}"
        return flag_name


def _append_day_boss(ctx: _OverlayContext, day: int, pattern: MapPattern) -> None:
    """Append night-circle icon and Day 1 or Day 2 boss labels."""
    base_pos = pattern.day1_pos if day == 1 else pattern.day2_pos
    boss_id = pattern.day1_boss if day == 1 else pattern.day2_boss
    extra_boss_id = pattern.day1_extra_boss if day == 1 else pattern.day2_extra_boss
    x_pos, y_pos = ctx.scale_pos(base_pos)
    name = ctx.name(boss_id) or ctx.tr("drawing.unknown_boss")
    ctx.icons.append(((x_pos, y_pos), ctx.icon("icons/night_circle.png", (112, 112))))
    ctx.texts.append(
        (
            (x_pos, y_pos + ctx.scale_int(40)),
            ctx.tr("drawing.day_boss", day=day, name=name),
            ctx.font_large,
            _DAY_BOSS_COLOR,
            ctx.outline_w,
            _OUTLINE_COLOR,
        )
    )
    if extra_boss_id != -1 and (extra_name := ctx.name(extra_boss_id)):
        ctx.texts.append(
            (
                (x_pos, y_pos + ctx.scale_int(60)),
                ctx.tr("drawing.extra_boss", name=extra_name),
                ctx.font_large,
                _WHITE,
                ctx.outline_w,
                _OUTLINE_COLOR,
            )
        )


def _append_boss_construct(
    ctx: _OverlayContext, pos: Position, construct: Construct, castle_refs: tuple[Position, Position]
) -> None:
    """Append field, rooftop, or basement boss icon and label."""
    upperfloor_pos, basement_pos = castle_refs
    x_pos, y_pos = pos
    ctype = construct.type
    name = ctx.name(ctype) or (ctx.tr("drawing.unknown_boss") if ctx.info.categories else "")
    is_upper = construct.pos_index in (756, 2756) if ctx.info.categories else pos == upperfloor_pos
    is_basement = construct.pos_index in (757, 2757) if ctx.info.categories else pos == basement_pos
    if is_upper:
        x_pos += ctx.scale_int(13)
        y_pos -= ctx.scale_int(10)
        name = ctx.tr("drawing.rooftop", name=name)
    elif is_basement:
        x_pos -= ctx.scale_int(13)
        y_pos += ctx.scale_int(10)
        name = ctx.tr("drawing.basement", name=name)
    else:
        y_pos += ctx.scale_int(15)
        boss_icon = ctx.info.categories.boss_icons.get(ctype) if ctx.info.categories else None
        if boss_icon == "boss1" or ctype in BOSS1_CTYPES:
            ctx.icons.append(((x_pos, y_pos - ctx.scale_int(20)), ctx.icon("icons/boss1.png", (24, 24))))
        elif boss_icon == "boss2" or ctype in BOSS2_CTYPES:
            ctx.icons.append(((x_pos, y_pos - ctx.scale_int(20)), ctx.icon("icons/boss2.png", (24, 24))))
    if not name:
        return
    color = _WHITE if not construct.is_underground else (200, 200, 255, 255)
    ctx.texts.append(
        (
            (x_pos, y_pos),
            _underground_label(name, construct.is_underground),
            ctx.font_large,
            color,
            ctx.outline_w,
            _OUTLINE_COLOR,
        )
    )


def _append_tgh_castle(
    ctx: _OverlayContext, pos: Position, ctype: int, sewers: tuple[list[int], list[int]]
) -> None:
    """Append Great Hollow castle label and its associated sewer construct labels."""
    sewer_536, sewer_535 = sewers
    x_pos = pos[0] + ctx.scale_int(5)
    y_pos = pos[1] + ctx.scale_int(25)
    is_536 = _has_prefix(ctype, "536")
    color = _IN_CIRCLE_COLOR if (is_536 ^ ctx.day2_lefttop) else _OUT_CIRCLE_COLOR
    ctx.texts.append(((x_pos, y_pos), ctx.name(ctype), ctx.font_large, color, ctx.outline_w, _OUTLINE_COLOR))
    attached = sewer_536 if is_536 else (sewer_535 if _has_prefix(ctype, "535") else ())
    step_y = ctx.scale_int(20)
    for sewer_type in attached:
        y_pos += step_y
        ctx.texts.append(
            ((x_pos, y_pos), f"↓{ctx.name(sewer_type)}", ctx.font_large, color, ctx.outline_w, _OUTLINE_COLOR)
        )


def _append_poi_construct(ctx: _OverlayContext, pos: Position, construct: Construct) -> None:
    """Append mage tower, carriage, and standard landmark POI annotations."""
    x_pos, y_pos = pos
    ctype = construct.type
    categories = ctx.info.categories
    poi_key = ctx.env.poi_key_fn(ctx.info, ctype)

    # Mage tower labels sit slightly lower for MMV expanded tower types.
    is_mage = (
        poi_key in _MAGE_TOWER_POI_KEYS and ctype != 51150
        if categories
        else _has_prefix(ctype, "400", "5110")
    )
    if is_mage:
        if categories and 40101 <= ctype <= 40908:
            y_pos += ctx.scale_int(15)
        ctx.texts.append(
            (
                (x_pos, y_pos),
                ctx.name(ctype),
                ctx.font_small,
                (210, 255, 200, 255),
                ctx.outline_w,
                _OUTLINE_COLOR,
            )
        )

    if _has_prefix(ctype, "4500", "4501", "51150"):
        ctx.icons.append(((x_pos, y_pos), ctx.icon("icons/carriage.png", (32, 32))))

    is_landmark = (
        poi_key in _LANDMARK_POI_KEYS
        if categories
        else _has_prefix(ctype, "30", "32", "34", "38", "500", "501", "524", "525")
    )
    if is_landmark:
        color = (200, 220, 150, 255) if not construct.is_underground else (250, 200, 250, 255)
        y_pos += ctx.scale_int(15)
        ctx.texts.append(
            (
                (x_pos, y_pos),
                _underground_label(ctx.name(ctype), construct.is_underground),
                ctx.font_small,
                color,
                ctx.outline_w,
                _OUTLINE_COLOR,
            )
        )


def _append_event_and_service_construct(
    ctx: _OverlayContext, pattern: MapPattern, pos: Position, construct: Construct
) -> None:
    """Append special event markers, flask churches, and merchant locations."""
    x_pos, y_pos = pos
    ctype = construct.type
    categories = ctx.info.categories
    poi_key = ctx.env.poi_key_fn(ctx.info, ctype)

    # Special events (frenzy tower uses its own full-map overlay).
    if (
        200 <= ctype // 100 <= 215
        and (categories or (pattern.id, ctype) not in HIDDEN_EVENT_POINTS)
        and (not categories or construct.is_display)
    ):
        ctx.icons.append(((x_pos, y_pos), ctx.icon("icons/event.png", (45, 45))))
        y_pos += ctx.scale_int(15)
        ctx.texts.append(
            (
                (x_pos, y_pos),
                ctx.event_text(pattern),
                ctx.font_small,
                _OUT_CIRCLE_COLOR,
                ctx.outline_w,
                _OUTLINE_COLOR,
            )
        )

    # Flask church marker.
    if poi_key in _FLASK_POI_KEYS if categories else _has_prefix(ctype, "510", "41"):
        y_pos += ctx.scale_int(15)
        ctx.texts.append(
            (
                (x_pos, y_pos),
                _underground_label(ctx.tr("drawing.flask"), construct.is_underground),
                ctx.font_small,
                _YELLOW,
                ctx.outline_w,
                _OUTLINE_COLOR,
            )
        )

    # Demon merchant and merchant village markers.
    if ctype == DEMON_MERCHANT_TYPE or _has_prefix(ctype, "379"):
        label, color = (
            ("demon_merchant", (160, 204, 175, 255))
            if ctype == DEMON_MERCHANT_TYPE
            else ("merchant_village", (235, 200, 140, 255))
        )
        y_pos += ctx.scale_int(15)
        ctx.texts.append(
            (
                (x_pos, y_pos),
                _underground_label(ctx.tr(f"drawing.{label}"), construct.is_underground),
                ctx.font_small,
                color,
                ctx.outline_w,
                _OUTLINE_COLOR,
            )
        )


def _append_construct_annotations(ctx: _OverlayContext, pattern: MapPattern) -> None:
    """Walk every pattern construct and queue its icons and labels."""
    constructions = list(pattern.constructions())
    sewers = (
        [c.type for _, c in constructions if c.type in _SEWER_536_TYPES],
        [c.type for _, c in constructions if c.type in _SEWER_535_TYPES],
    )
    castle_refs = (ctx.scale_pos((328, 409)), ctx.scale_pos((355, 409)))
    categories = ctx.info.categories

    for raw_pos, construct in constructions:
        pos = ctx.scale_pos(raw_pos)
        ctype = construct.type
        if ctx.info.is_boss_type(ctype):
            _append_boss_construct(ctx, pos, construct, castle_refs)
        if ctx.info.is_castle_type(ctype):
            cx, cy = pos[0] - ctx.scale_int(15), pos[1] - ctx.scale_int(30)
            ctx.texts.append(
                ((cx, cy), ctx.name(ctype), ctx.font_large, _YELLOW, ctx.outline_w, _OUTLINE_COLOR)
            )
        is_tgh_castle = (
            ctype in _TGH_CASTLE_TYPES if categories else _has_prefix(ctype, "5358", "5359", "5367", "5368")
        )
        if is_tgh_castle:
            _append_tgh_castle(ctx, pos, ctype, sewers)
        _append_poi_construct(ctx, pos, construct)
        _append_event_and_service_construct(ctx, pattern, pos, construct)
        if construct.pos_index in _TGH_FLOOR_BOSS_POS_INDEX:
            floor_pos, floor_num = _TGH_FLOOR_BOSS_POS_INDEX[construct.pos_index]
            fx, fy = ctx.scale_pos((100, 280) if floor_pos == "LT" else (680, 530))
            fy += ctx.scale_int((3 - floor_num) * 20)
            color = _IN_CIRCLE_COLOR if (ctx.day2_lefttop ^ (floor_pos == "RB")) else _OUT_CIRCLE_COLOR
            ctx.texts.append(
                (
                    (fx, fy),
                    ctx.tr("drawing.floor_boss", floor=floor_num, name=ctx.name(ctype)),
                    ctx.font_large,
                    color,
                    ctx.outline_w,
                    _OUTLINE_COLOR,
                )
            )


def _append_special_markers(ctx: _OverlayContext, pattern: MapPattern) -> None:
    """Append treasure chests, frenzy tower overlay, and scarlet-rot blessing marker."""
    if positions := ctx.env.treasure_positions.get((pattern.earth_shifting, pattern.treasure)):
        treasure_icon = ctx.icon("icons/treasure.png", (30, 30))
        ctx.icons.extend((ctx.scale_pos(pos), treasure_icon) for pos in positions)
    if pattern.event_value == 3080:
        frenzy = ctx.icon(f"frenzy/Frenzy_{pattern.evpat_flag}.png", (800, 800))
        ctx.icons.append((ctx.scale_pos((375, 375)), frenzy))
    if base_pos := _ROTREW_BASE_POSITIONS.get(pattern.rot_rew):
        pos = ctx.scale_pos(base_pos)
        ctx.icons.append((pos, ctx.icon("icons/rot_rew.png", (37, 37))))
        ctx.texts.append(
            (
                (pos[0], pos[1] + ctx.scale_int(20)),
                ctx.tr("drawing.blessing"),
                ctx.font_small,
                _OUT_CIRCLE_COLOR,
                ctx.outline_w,
                _OUTLINE_COLOR,
            )
        )


def _append_header_lines(
    ctx: _OverlayContext, match_result: MapPatternMatchResult, result_index: int
) -> None:
    """Append top-left map ID, Great Hollow Day 2 circle, and event summary headers."""
    pattern = match_result.pattern
    header_font = ctx.scale_int(22)
    header_outline = ctx.scale_int(3)
    y_offset = 0

    summary = f"#{pattern.id}"
    if match_result.error is not None:
        summary += f" (#{result_index + 1} E:{match_result.error})"
    summary += f"  {ctx.name(pattern.earth_shifting + 200000)} - {ctx.name(pattern.nightlord + 100000)}"
    if match_result.nightlord is None:
        summary += ctx.tr("drawing.hidden_nightlord")
    ctx.texts.append(
        (ctx.scale_pos((20, 10)), summary, header_font, _WHITE, header_outline, _OUTLINE_COLOR, "lt")
    )
    y_offset += 28

    if pattern.earth_shifting == 4:
        corner = ctx.tr("drawing.upper_left" if ctx.day2_lefttop else "drawing.lower_right")
        ctx.texts.append(
            (
                ctx.scale_pos((20, 10 + y_offset)),
                ctx.tr("drawing.day2_circle", position=corner),
                header_font,
                _WHITE,
                header_outline,
                _OUTLINE_COLOR,
                "lt",
            )
        )
        y_offset += 28

    if (event_text := ctx.event_text(pattern)) and pattern.event_flag != 7706:
        ctx.texts.append(
            (
                ctx.scale_pos((20, 10 + y_offset)),
                ctx.tr("drawing.event", name=event_text),
                header_font,
                _YELLOW,
                header_outline,
                _OUTLINE_COLOR,
                "lt",
            )
        )


def render_overlay_image(
    env: OverlayRenderEnv,
    match_result: MapPatternMatchResult,
    draw_size: tuple[int, int],
    result_index: int,
    *,
    width_scale: float = 1.0,
) -> Image.Image:
    """Render a transparent RGBA overlay for ``match_result`` at ``draw_size``."""
    pattern = match_result.pattern
    ctx = _OverlayContext(
        env=env,
        draw_size=draw_size,
        day2_lefttop=(pattern.day2_pos_idx == 12000),
    )
    _append_day_boss(ctx, 1, pattern)
    _append_day_boss(ctx, 2, pattern)
    _append_construct_annotations(ctx, pattern)
    _append_special_markers(ctx, pattern)
    landmark_text_count = len(ctx.texts)
    _append_header_lines(ctx, match_result, result_index)

    img = Image.new("RGBA", draw_size)
    for icon_pos, icon_image in ctx.icons:
        env.draw_icon_fn(img, icon_pos, icon_image)
    for index, text_args in enumerate(ctx.texts):
        env.draw_text_fn(img, *text_args, width_scale=width_scale if index < landmark_text_count else 1.0)
    return img
