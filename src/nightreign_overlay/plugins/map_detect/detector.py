"""Faithful legacy full-map, terrain, nightlord, POI recognition and complete overlay rendering."""

from __future__ import annotations

import gc
import os
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from nightreign_overlay.core.images import read_cv2_image
from nightreign_overlay.core.log import get_logger
from nightreign_overlay.plugins.map_detect.config import MapDetectionSettings
from nightreign_overlay.plugins.map_detect.image_utils import (
    align_image,
    compute_sift_features,
    draw_icon,
    draw_text,
    match_template,
    paste_cv2,
)
from nightreign_overlay.plugins.map_detect.localization import load_names, rendering_translator
from nightreign_overlay.plugins.map_detect.map_info import (
    STD_MAP_SIZE,
    Construct,
    ConstructCategories,
    MapInfo,
    MapPattern,
    Position,
    load_map_info,
    load_treasure_positions,
)
from nightreign_overlay.plugins.map_detect.overlay_renderer import OverlayRenderEnv, render_overlay_image
from nightreign_overlay.plugins.map_detect.poi_cnn import BASE_CLASSES, PoiCnn
from nightreign_overlay.plugins.map_detect.resources import (
    MMV_2_19,
    VANILLA,
    get_data_path,
    terrain_ids,
    terrain_image,
    version_data_dir,
)

log = get_logger(__name__)

CV2_RESIZE_METHOD = cv2.INTER_CUBIC
PIL_RESAMPLE_METHOD = Image.Resampling.BICUBIC
_GC_DRAW_INTERVAL = 5
_UNSET = object()

CHECK_FULL_MAP_STD_SIZE = (100, 100)

MATCH_EARTH_SHIFTING_SIZE = (100, 100)
MATCH_EARTH_SHIFTING_REGION = (
    int(MATCH_EARTH_SHIFTING_SIZE[0] * 0.2),
    int(MATCH_EARTH_SHIFTING_SIZE[1] * 0.2),
    int(MATCH_EARTH_SHIFTING_SIZE[0] * 0.6),
    int(MATCH_EARTH_SHIFTING_SIZE[1] * 0.6),
)
MATCH_EARTH_SHIFTING_OFFSET_AND_STRIDE = (5, 1)
MATCH_EARTH_SHIFTING_SCALES = (0.95, 1.05, 7)
MAG_BG_FOR_POI_MATCH_INDEX_MAP = {
    # 除了大空洞，其他使用普通地图背景进行POI匹配（因为特殊地形内不会匹配，所以没有问题）
    0: 0,
    1: 0,
    2: 0,
    3: 0,
    4: 4,
    5: 0,
}

MATCH_NIGHTLORD_SIZE = (300, 300)
MATCH_NIGHTLORD_SCALES = (0.9, 1.1, 7)
_ALIGN_REGION = (
    int(STD_MAP_SIZE[0] * 0.2),
    int(STD_MAP_SIZE[1] * 0.2),
    int(STD_MAP_SIZE[0] * 0.6),
    int(STD_MAP_SIZE[1] * 0.6),
)


@lru_cache(maxsize=256)
def _load_pil_image_cached(resolved_path: str, size: tuple[int, int] | None) -> Image.Image:
    """Decode RGBA assets once per resolved path and cache resized variants."""
    if size is not None:
        return _load_pil_image_cached(resolved_path, None).resize(size, resample=PIL_RESAMPLE_METHOD)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Image file not found: {resolved_path}")
    with Image.open(resolved_path) as source:
        image = source.convert("RGBA")
        image.load()
    return image


def open_pil_image(path: str, size: tuple[int, int] | None = None) -> Image.Image:
    """Load an RGBA asset from the bundled data directory with in-memory caching."""
    return _load_pil_image_cached(get_data_path(path), size)


def open_cv2_image(path: str, size: tuple[int, int] | None = None) -> np.ndarray:
    """Load an RGB NumPy array from the bundled data directory, optionally resized."""
    resolved = get_data_path(path)
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Image file not found: {resolved}")
    image = cv2.cvtColor(read_cv2_image(resolved), cv2.COLOR_BGR2RGB)
    if size is not None:
        image = cv2.resize(image, size, interpolation=CV2_RESIZE_METHOD)
    return image


POI_ICON_SCALE = {
    30: 0.35,
    32: 0.5,
    34: 0.4,
    37: 0.4,
    38: 0.3,
    40: 0.4,
    41: 0.38,
    510: 0.38,
    511: 0.4,
    500: 0.15,
    501: 0.2,
    524: 0.3,
    525: 0.4,
    535: 0.15,
    536: 0.18,
}
POI_ICON_OFFSET = {
    500: (0, -3),
    501: (0, 3),
    535: (-3, -3),
    536: (0, -2),
}
POI_ICONS = {ctype: open_pil_image(f"icons/construct/{ctype}.png") for ctype in POI_ICON_SCALE}
STD_POI_SIZE = (45, 45)


class Attribute(Enum):
    FIRE = 0
    MAGIC = 1
    THUNDER = 2
    HOLY = 3


class Condition(Enum):
    BLEED = 0
    FROST = 1
    DEATH = 2
    FRENZY = 3
    CORRUPTION = 4
    POISON = 5
    SLEEP = 6


ATTRIBUTE_IMAGES = {
    k: open_pil_image(f"icons/attribute/{k.value}.png") for k in Attribute.__members__.values()
}
CONDITION_IMAGES = {
    k: open_pil_image(f"icons/condition/{k.value}.png") for k in Condition.__members__.values()
}
SUBICON_IMAGES = {**ATTRIBUTE_IMAGES, **CONDITION_IMAGES}

CTYPE_SUBICON_MAP: dict[int, Attribute | Condition] = {
    30301: Attribute.MAGIC,  # 结晶人要塞-魔
    32101: Attribute.FIRE,  # 红狮子营地-火
    32102: Attribute.THUNDER,  # 骑士营地-雷
    32200: Attribute.FIRE,  # 战车营地-火
    32201: Condition.FRENZY,  # 癫火营地-癫火
    34001: Condition.BLEED,  # 鲜血遗迹-出血
    34002: Condition.FROST,  # 萨米尔遗迹-冻伤
    34003: Attribute.HOLY,  # 白金遗迹-圣
    34100: Condition.POISON,  # 调香师遗迹-中毒
    34101: Condition.POISON,  # 堕落调香师遗迹-中毒
    34102: Attribute.MAGIC,  # 法师遗迹-魔
    34103: Condition.FROST,  # 白金射手遗迹-冻伤
    34104: Condition.SLEEP,  # 卢恩熊遗迹-睡眠
    34200: Condition.DEATH,  # 蚯蚓脸遗迹-咒死
    34300: Attribute.THUNDER,  # 兽人遗迹-雷
    38000: Attribute.HOLY,  # 使者教堂-圣
    38100: Attribute.FIRE,  # 火焰教堂-火
    # dlc
    50001: Condition.POISON,  # 毒沼泽
    50011: Condition.POISON,  # 毒沼泽
    50020: Condition.FROST,  # 冻伤沼泽
    50030: Condition.SLEEP,  # 睡眠沼泽
    50040: Condition.CORRUPTION,  # 腐败沼泽
    50050: Condition.FRENZY,  # 癫火沼泽
    50060: Condition.BLEED,  # 出血沼泽
    50102: Condition.BLEED,  # 出血锻造村
    50103: Attribute.THUNDER,  # 雷锻造村
    50104: Attribute.HOLY,  # 圣锻造村
    50113: Attribute.FIRE,  # 火锻造村
    50114: Condition.POISON,  # 毒锻造村
    50116: Attribute.THUNDER,  # 雷锻造村
    53580: Attribute.FIRE,  # 火左上城
    53590: Attribute.MAGIC,  # 魔左上城
    53670: Condition.CORRUPTION,  # 腐败右下城
    53680: Attribute.HOLY,  # 圣右下城
    52500: Condition.BLEED,  # 血左废墟
    52520: Condition.POISON,  # 毒左废墟
    52570: Condition.SLEEP,  # 催眠右下废墟
    52550: Attribute.MAGIC,  # 魔右下废墟
    52450: Condition.SLEEP,  # 催眠右上教堂
    52460: Attribute.THUNDER,  # 雷右上教堂
    52400: Attribute.HOLY,  # 圣下教堂
    52420: Condition.FROST,  # 冻伤下教堂
}


def get_poi_key(ctype: int) -> int | None:
    """Return the base icon category key for ``ctype``."""
    if ctype // 100 in POI_ICONS:
        return ctype // 100
    if ctype // 1000 in POI_ICONS:
        return ctype // 1000
    return None


def match_prefix(ctype: int, prefix: list[int] | int) -> bool:
    """Return whether decimal ``ctype`` begins with any integer in ``prefix``."""
    prefixes = [prefix] if isinstance(prefix, int) else prefix
    for candidate in prefixes:
        if candidate == 0:
            if ctype == 0:
                return True
            continue
        value = ctype
        while value >= candidate:
            if value == candidate:
                return True
            value //= 10
    return False


def has_same_base_icon(ctype1: int, ctype2: int) -> bool:
    """Return whether two construct types share the same base POI icon."""
    if ctype1 // 10000 == 5 or ctype2 // 10000 == 5:
        return ctype1 // 100 == ctype2 // 100  # DLC建筑必须前三位完全相同才共用图标
    return ctype1 // 1000 == ctype2 // 1000


@dataclass
class SubPoiInfo:
    ctypes: set[int]
    image: Image.Image


@dataclass
class PoiCategoryInfo:
    base_image: Image.Image
    subtypes: dict[Attribute | Condition | None, SubPoiInfo]
    resized_images: dict[tuple[int, int], Image.Image] = field(default_factory=dict)

    def get_resized_image(self, size: tuple[int, int]) -> Image.Image:
        """Return ``base_image`` resized to ``size``, cached per category."""
        if size not in self.resized_images:
            self.resized_images[size] = self.base_image.resize(size, resample=PIL_RESAMPLE_METHOD)
        return self.resized_images[size]


def get_poi_image(
    construct_type: int, with_subicon: bool = False, *, info: MapInfo | None = None
) -> Image.Image:
    """Compose a standard 45x45 POI icon with an optional attribute/condition badge."""
    poi_key = poi_key_for(info, construct_type) if info else get_poi_key(construct_type)
    offset_x, offset_y = POI_ICON_OFFSET.get(poi_key, (0, 0))
    cx, cy = STD_POI_SIZE[0] // 2, STD_POI_SIZE[1] // 2
    img = Image.new("RGBA", STD_POI_SIZE, (0, 0, 0, 0))
    if not construct_type:
        return img
    icon, icon_scale = POI_ICONS[poi_key], POI_ICON_SCALE[poi_key]
    icon_size = (
        int(icon.size[0] * icon_scale * STD_MAP_SIZE[0] / 750),
        int(icon.size[1] * icon_scale * STD_MAP_SIZE[1] / 750),
    )
    resized_icon = icon.resize(icon_size, resample=PIL_RESAMPLE_METHOD)
    img.alpha_composite(
        resized_icon,
        (cx - icon_size[0] // 2 + offset_x, cy - icon_size[1] // 2 + offset_y),
    )
    if with_subicon and (badge := poi_subicon_for(info, construct_type)) is not None:
        subicon = SUBICON_IMAGES[badge]
        subicon_size = (int(STD_MAP_SIZE[0] * 0.0195), int(STD_MAP_SIZE[1] * 0.0195))
        resized_subicon = subicon.resize(subicon_size, resample=PIL_RESAMPLE_METHOD)
        subicon_pos = (
            int(cx - subicon_size[0] / 2 + STD_MAP_SIZE[0] * 0.013),
            int(cy + subicon_size[1] / 2 + STD_MAP_SIZE[1] * -0.007),
        )
        img.alpha_composite(resized_subicon, subicon_pos)
    return img


def load_default_map_info(language: str = "zh_CN", game_version: str = VANILLA) -> MapInfo:
    """Bundled map CSVs with display names in ``language``."""
    directory = version_data_dir(game_version)
    categories = (
        ConstructCategories.load(
            get_data_path(f"{directory}/construct_categories.csv"),
            get_data_path(f"{directory}/missing_poi_icons.csv"),
        )
        if game_version == MMV_2_19
        else None
    )
    info = load_map_info(
        get_data_path(f"{directory}/map_patterns.csv"),
        get_data_path(f"{directory}/constructs.csv"),
        get_data_path(f"i18n/{game_version}/zh_CN-names.csv"),
        get_data_path(f"{directory}/positions.csv"),
        categories=categories,
    )
    info.name_dict = load_names(language, game_version=game_version)
    return info


def poi_key_for(info: MapInfo, ctype: int) -> int | None:
    """Resolve the POI category key for ``ctype`` under vanilla or MMV rules."""
    return info.categories.pois.get(ctype) if info.categories else get_poi_key(ctype)


def _poi_match_penalty(
    same_base: bool, subicon: Attribute | Condition | None, expected_subicon: Attribute | Condition | None
) -> tuple[int, int]:
    """Return error and negative score for comparison in map ranking order."""
    if not same_base:
        return (3, -1) if subicon == expected_subicon else (10, 0)
    if subicon == expected_subicon:
        return 0, -10
    if subicon or expected_subicon:
        return 10, 0
    return 1, -3


def poi_subicon_for(info: MapInfo | None, ctype: int) -> Attribute | Condition | None:
    """Resolve the corner badge enum for ``ctype`` under vanilla or MMV rules."""
    if info and info.categories:
        if ctype == 30000:
            return Condition.BLEED
        if ctype in (40101, 40102, 40103):
            return Attribute.HOLY
    return CTYPE_SUBICON_MAP.get(ctype)


def build_poi_categories(info: MapInfo) -> tuple[dict[int, Image.Image], dict[int, PoiCategoryInfo]]:
    """POI icons per construct type and per base-icon category (``0`` is the empty category)."""
    all_poi_construct_types: set[int] = set()
    for es in info.all_earth_shiftings:
        for nl in info.all_nightlords:
            all_poi_construct_types.update(info.all_poi_construct_type.get((es, nl), set()))

    all_poi_images: dict[int, Image.Image] = {}
    poi_cate_info: dict[int, PoiCategoryInfo] = {}
    for ctype in all_poi_construct_types:
        if not (poi_key := poi_key_for(info, ctype)):
            continue
        cate = poi_cate_info.setdefault(
            poi_key,
            PoiCategoryInfo(base_image=get_poi_image(ctype, info=info), subtypes={}),
        )
        subicon = poi_subicon_for(info, ctype)
        if subicon not in cate.subtypes:
            cate.subtypes[subicon] = SubPoiInfo(
                ctypes=set(),
                image=get_poi_image(ctype, with_subicon=True, info=info),
            )
        cate.subtypes[subicon].ctypes.add(ctype)
        all_poi_images[ctype] = cate.subtypes[subicon].image

    empty_img = Image.new("RGBA", STD_POI_SIZE, (0, 0, 0, 0))
    all_poi_images[0] = empty_img
    poi_cate_info[0] = PoiCategoryInfo(
        base_image=empty_img,
        subtypes={None: SubPoiInfo(ctypes={0}, image=empty_img)},
    )
    return all_poi_images, poi_cate_info


@dataclass
class MapPatternMatchResult:
    pattern: MapPattern
    nightlord: int | None
    score: int
    error: int


@dataclass
class MapDetectParam:
    map_region: tuple[int, int, int, int] | None = None
    img: np.ndarray | None = None
    earth_shifting: int | None = None
    do_match_full_map: bool = False
    do_match_earth_shifting: bool = False
    do_match_pattern: bool = False
    return_pattern_topk: int | None = None
    # Recognize only these POI positions; ``nightlord`` narrows their possible types.
    poi_positions: list[Position] | None = None
    nightlord: int | None = None
    # Draw known patterns in this order without matching; needs no image.
    draw_pattern_ids: list[int] | None = None


@dataclass
class MapDetectResult:
    img: np.ndarray | None = None
    is_full_map: bool | None = None
    full_map_score: float | None = None
    earth_shifting: int | None = None
    earth_shifting_score: float | None = None
    nightlord: int | None = None
    nightlord_score: float | None = None
    patterns: list[MapPattern] | None = None
    pattern_errors: list[int] | None = None
    overlay_images: list[Image.Image] | None = None
    poi_types: dict[Position, int] | None = None
    poi_scores: dict[Position, float] | None = None
    debug_images: dict[str, np.ndarray] | None = None


def _shadow_percentile(rgb: np.ndarray) -> np.ndarray:
    """First percentile per channel, with the same linear interpolation as NumPy."""
    if rgb.dtype != np.uint8:
        return np.percentile(rgb.reshape(-1, 3), 1, axis=0)
    rank = (rgb.shape[0] * rgb.shape[1] - 1) * 0.01
    lower = int(rank)
    fraction = rank - lower
    upper = lower + bool(fraction)
    shadows = np.empty(3, dtype=np.float64)
    for channel in range(3):
        counts = cv2.calcHist([rgb], [channel], None, [256], [0, 256]).ravel()
        low, high = np.searchsorted(counts.cumsum(), (lower, upper), side="right")
        delta = high - low
        # Match NumPy's lerp order on both sides of the midpoint, including threshold ties.
        shadows[channel] = low + delta * fraction if fraction < 0.5 else high - delta * (1 - fraction)
    return shadows


def _terrain_ncc_vector(image: np.ndarray) -> np.ndarray:
    """Build a zero-mean equalized center grayscale vector for terrain NCC."""
    margin = MATCH_EARTH_SHIFTING_SIZE[0] // 8
    resized = cv2.resize(image, MATCH_EARTH_SHIFTING_SIZE, interpolation=CV2_RESIZE_METHOD)
    gray = cv2.equalizeHist(cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY))
    center = gray[margin:-margin, margin:-margin].astype(np.float32).ravel()
    return center - center.mean()


def _load_nightlord_templates() -> tuple[tuple[int | None, np.ndarray], ...]:
    """Build compact 24x24 RGB nightlord templates in canonical matching order."""
    # Preserve the original matching order, including ties between normal and evernight variants.
    assets = [(None, "unk"), *((i, str(i)) for i in range(10)), *((i, f"e{i}") for i in range(9))]
    background = open_pil_image("icons/nightlord/bg.png")
    cx, cy = background.width // 2, background.height // 2
    size = (int(MATCH_NIGHTLORD_SIZE[0] * 0.2), int(MATCH_NIGHTLORD_SIZE[1] * 0.2))
    templates = []
    for nightlord, key in assets:
        icon = open_pil_image(f"icons/nightlord/{key}.png")
        scale = 0.8 if nightlord is not None else 0.9
        icon = icon.resize((int(icon.width * scale), int(icon.height * scale)), resample=PIL_RESAMPLE_METHOD)
        image = background.copy()
        image.alpha_composite(icon, (cx - icon.width // 2, cy - icon.height // 2))
        image = image.resize(size, resample=PIL_RESAMPLE_METHOD)
        w, h = image.size
        image = image.crop((int(w * 0.3), int(h * 0.3), int(w * 0.7), int(h * 0.7)))
        templates.append((nightlord, np.array(image.convert("RGB"))))
    return tuple(templates)


def _prescale_nightlord_templates(
    templates: tuple[tuple[int | None, np.ndarray], ...],
) -> tuple[tuple[int | None, tuple[np.ndarray, ...]], ...]:
    """Pre-resize every nightlord template across MATCH_NIGHTLORD_SCALES once."""
    scales = np.linspace(
        MATCH_NIGHTLORD_SCALES[0],
        MATCH_NIGHTLORD_SCALES[1],
        num=MATCH_NIGHTLORD_SCALES[2],
        endpoint=True,
    )
    scaled: list[tuple[int | None, tuple[np.ndarray, ...]]] = []
    for nightlord, icon in templates:
        variants = tuple(cv2.resize(icon, (int(icon.shape[1] * s), int(icon.shape[0] * s))) for s in scales)
        scaled.append((nightlord, variants))
    return tuple(scaled)


def _min_centered_circle_error(
    circles: np.ndarray | None, center_x: float, center_y: float, target_radius: float
) -> float:
    """Return the minimum squared radius error among circles within 8px of center."""
    if circles is None:
        return float("inf")
    best = float("inf")
    for cx, cy, radius in circles[0]:
        if abs(cx - center_x) <= 8 and abs(cy - center_y) <= 8:
            best = min(best, float((radius - target_radius) ** 2))
    return best


def _hough_circle_error(gray: np.ndarray, config: MapDetectionSettings) -> float:
    """Measure squared radius error for a centered lower-left circular HUD."""
    height, width = gray.shape[:2]
    center_x, center_y = width * 0.5, height * 0.5
    min_radius, max_radius = int(height * 0.4), int(height * 0.5)
    target_radius = height * 0.425
    threshold = config.full_map_error_threshold
    error = float("inf")
    for smooth in (False, True):
        # A light fallback suppresses sharpening halos without weakening position/radius checks.
        edges = cv2.GaussianBlur(gray, (3, 3), 0.4) if smooth else gray
        for thres in config.full_map_hough_circle_thres:
            res = cv2.HoughCircles(
                edges,
                cv2.HOUGH_GRADIENT,
                dp=1,
                minDist=20,
                param1=thres,
                param2=30,
                minRadius=min_radius,
                maxRadius=max_radius,
            )
            error = min(error, _min_centered_circle_error(res, center_x, center_y, target_radius))
            if error <= threshold:
                return error
    return error


def _corner_index_for_subicon(subicon: Attribute | Condition | None) -> int:
    """Map an Attribute/Condition badge enum to its PoiCnn corner logit index."""
    if isinstance(subicon, Condition):
        return subicon.value + 1
    if isinstance(subicon, Attribute):
        return subicon.value + 8
    return 0


class MapDetector:
    """Detect open maps, terrain, nightlord, POIs, patterns, and draw transparent overlays."""

    def __init__(
        self,
        config: MapDetectionSettings | None = None,
        *,
        language: str | None = None,
        game_version: str = VANILLA,
    ) -> None:
        self._reported_draw_failure = False
        self._reported_alignment_failure = False
        self.config = config or MapDetectionSettings()
        localized = rendering_translator(language)
        self.language = localized.language
        self._tr = lambda key, **kwargs: localized.tr("map_detect", key, **kwargs)
        self.info = load_default_map_info(localized.language, game_version)
        self._treasure_positions = load_treasure_positions(get_data_path("csv/treasure_positions.csv"))
        self._terrain_ids = terrain_ids(game_version)

        self._draws_since_gc = 0
        self._poi_cnn: PoiCnn | None = None
        self._last_debug_images: dict[str, np.ndarray] = {}
        self._terrain_ncc_templates: tuple[np.ndarray, ...] | None = None
        self._nightlord_templates: tuple[tuple[int | None, np.ndarray], ...] | None = None
        self._nightlord_scaled_templates: tuple[tuple[int | None, tuple[np.ndarray, ...]], ...] | None = None
        self._poi_bg_cache: dict[
            int, tuple[np.ndarray, tuple[tuple[cv2.KeyPoint, ...], np.ndarray | None]]
        ] = {}
        self._poi_rgb_cache: dict[int, np.ndarray] = {}

        self.all_poi_images, self.poi_cate_info = build_poi_categories(self.info)

    def _match_full_map(self, img: np.ndarray) -> float:
        """Find the lower-left circular HUD at its calibrated position and scale.

        Normalize local contrast before Hough voting so dark/low-contrast maps
        retain their edges. Before normalization, reject insufficient contrast
        and obvious raised/tinted shadow floors from a solid-color backdrop.
        """
        if img.ndim != 3 or img.shape[2] != 3 or min(img.shape[:2]) < 5:
            return float("inf")
        # Fast bilinear thumbnail for per-frame shadow-floor rejection.
        thumbnail = cv2.resize(img, (160, 160), interpolation=cv2.INTER_LINEAR)
        shadows = _shadow_percentile(thumbnail)
        if shadows.min() > 96 or np.ptp(shadows) > 56:
            return float("inf")
        corner = img[-int(img.shape[0] * 0.22) :, : int(img.shape[1] * 0.22)]
        corner_std = cv2.resize(corner, CHECK_FULL_MAP_STD_SIZE, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(corner_std, cv2.COLOR_RGB2GRAY)
        min_val, max_val, _, _ = cv2.minMaxLoc(gray)
        if max_val - min_val < 48:
            return float("inf")
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        error = _hough_circle_error(gray, self.config)
        log.debug("MapDetector: Full map match error: %.4f", error)
        return error

    def _match_earth_shifting(self, img: np.ndarray) -> tuple[int | None, float]:
        """Dispatch terrain recognition, returning the selected algorithm's native score."""
        if self.config.earth_shifting_algorithm == "template":
            return self._match_earth_shifting_template(img)
        return self._match_earth_shifting_ncc(img)

    def _match_earth_shifting_ncc(self, img: np.ndarray) -> tuple[int | None, float]:
        """Compare equalized grayscale centers, returning raw correlation in [-1, 1]."""
        t = time.time()
        center = _terrain_ncc_vector(img)
        center_energy = np.dot(center, center)
        if center_energy < 1e-7:
            return None, 0.0
        if self._terrain_ncc_templates is None:
            # Full-map checks never need terrain assets; keep only compact vectors after first use.
            self._terrain_ncc_templates = tuple(
                _terrain_ncc_vector(open_cv2_image(terrain_image(map_id))) for map_id in self._terrain_ids
            )
        best_map_id, best_correlation = None, -float("inf")
        for map_id, template in zip(self._terrain_ids, self._terrain_ncc_templates, strict=True):
            denominator = np.sqrt(center_energy * np.dot(template, template))
            correlation = 0.0 if denominator < 1e-7 else float(np.dot(center, template) / denominator)
            correlation = float(np.clip(correlation, -1.0, 1.0))
            if correlation > best_correlation:
                best_map_id, best_correlation = map_id, correlation
        log.info(
            "MapDetector: Match earth shifting (NCC): best map %s correlation %.4f, time cost: %.4fs",
            best_map_id,
            best_correlation,
            time.time() - t,
        )
        return best_map_id, best_correlation

    def _template_error_for_terrain(self, roi: np.ndarray, map_id: int) -> float:
        """Compute minimum median RGB L2 error across shift/scale grid for one terrain."""
        x, y, w, h = MATCH_EARTH_SHIFTING_REGION
        offset, stride = MATCH_EARTH_SHIFTING_OFFSET_AND_STRIDE
        min_scale, max_scale, scale_num = MATCH_EARTH_SHIFTING_SCALES
        map_img = open_cv2_image(terrain_image(map_id))
        score = float("inf")
        for scale in np.linspace(min_scale, max_scale, scale_num, endpoint=True):
            size = (int(MATCH_EARTH_SHIFTING_SIZE[0] * scale), int(MATCH_EARTH_SHIFTING_SIZE[1] * scale))
            map_resized = cv2.resize(map_img, size, interpolation=CV2_RESIZE_METHOD).astype(int)
            for dx in range(-offset, offset + 1, stride):
                for dy in range(-offset, offset + 1, stride):
                    diff = np.abs(roi - map_resized[y + dy : y + h + dy, x + dx : x + w + dx])
                    diff[diff > 100] = 0
                    score = min(score, float(np.median(np.linalg.norm(diff, axis=2))))
        return score

    def _match_earth_shifting_template(self, img: np.ndarray) -> tuple[int | None, float]:
        """Legacy color template matcher, retaining its original error scale."""
        t = time.time()
        resized = cv2.resize(img, MATCH_EARTH_SHIFTING_SIZE, interpolation=CV2_RESIZE_METHOD)
        x, y, w, h = MATCH_EARTH_SHIFTING_REGION
        roi = resized[y : y + h, x : x + w].astype(int)
        best_map_id, best_score = None, float("inf")
        for map_id in self._terrain_ids:
            score = self._template_error_for_terrain(roi, map_id)
            if score < best_score:
                best_score, best_map_id = score, map_id
        log.info(
            "MapDetector: Match earth shifting: best map %s score %.4f, time cost: %.4fs",
            best_map_id,
            best_score,
            time.time() - t,
        )
        return best_map_id, best_score

    def _match_nightlord(self, img: np.ndarray) -> tuple[int | None, float]:
        """Match the lower-left nightlord emblem against pre-scaled RGB templates."""
        t = time.time()
        resized = cv2.resize(img, MATCH_NIGHTLORD_SIZE, interpolation=CV2_RESIZE_METHOD)
        h, w = resized.shape[:2]
        roi = resized[-int(h * 0.15) : -int(h * 0.05), int(w * 0.06) : int(w * 0.16)]

        if self._nightlord_templates is None:
            self._nightlord_templates = _load_nightlord_templates()
            self._nightlord_scaled_templates = _prescale_nightlord_templates(self._nightlord_templates)
        elif self._nightlord_scaled_templates is None:
            self._nightlord_scaled_templates = _prescale_nightlord_templates(self._nightlord_templates)

        best_nightlord, best_score = None, float("inf")
        roi_h, roi_w = roi.shape[:2]
        for nightlord, variants in self._nightlord_scaled_templates:
            for template in variants:
                if template.shape[0] > roi_h or template.shape[1] > roi_w:
                    continue
                result = cv2.matchTemplate(roi, template, cv2.TM_SQDIFF_NORMED)
                min_val, _, _, _ = cv2.minMaxLoc(result)
                if min_val < best_score:
                    best_score = min_val
                    best_nightlord = nightlord

        log.info(
            "MapDetector: Match nightlord: best nightlord %s score %.4f, time cost: %.4fs",
            best_nightlord,
            best_score,
            time.time() - t,
        )
        return best_nightlord, best_score

    def _get_poi_image(self, construct_type: int, with_subicon: bool = False) -> Image.Image:
        return get_poi_image(construct_type, with_subicon, info=self.info)

    def _match_pois(
        self,
        map_img: np.ndarray,
        map_bg: np.ndarray,
        positions: list[Position],
        earth_shifting: int,
        nightlord: int | None = None,
    ) -> dict[Position, tuple[int, float]]:
        """Recognize a full batch or a manual selection using the configured backend."""
        if self.config.poi_algorithm == "template":
            return {
                pos: self._match_poi(map_img, map_bg, pos, earth_shifting, nightlord) for pos in positions
            }
        if not positions:
            return {}
        if self._poi_cnn is None:
            self._poi_cnn = PoiCnn()
        base, corner = self._poi_cnn.predict(map_img, positions)
        nightlords = [nightlord] if nightlord is not None else self.info.all_nightlords
        results = {}
        for i, pos in enumerate(positions):
            possible: set[int] = set()
            for nl in nightlords:
                possible.update(self.info.possible_poi_types.get((earth_shifting, nl, pos), set()))
            results[pos] = self._select_cnn_poi(base[i], corner[i], possible)
        return results

    def _select_cnn_poi(self, base: np.ndarray, corner: np.ndarray, possible: set[int]) -> tuple[int, float]:
        """Constrain base first, then constrain corners to that base at this position."""
        by_key: dict[int, list[int]] = {}
        for ctype in sorted(possible):
            key = poi_key_for(self.info, ctype) or 0
            if key in BASE_CLASSES:
                by_key.setdefault(key, []).append(ctype)
        if not by_key:
            return 0, 0.0
        key = max(by_key, key=lambda k: float(base[list(BASE_CLASSES[k])].sum()))
        candidates = by_key[key]
        best = max(
            candidates,
            key=lambda c: float(corner[_corner_index_for_subicon(poi_subicon_for(self.info, c))]),
        )
        best_corner_idx = _corner_index_for_subicon(poi_subicon_for(self.info, best))
        confidence = float(base[list(BASE_CLASSES[key])].sum() * corner[best_corner_idx])
        return best, confidence

    def _match_poi_base_template(
        self, img: np.ndarray, bg_rgba: Image.Image, possible_ctypes: set[int]
    ) -> tuple[int | None, float]:
        """Legacy template matcher for base POI category."""
        downsample_size = (16, 16)
        img_for_poi = cv2.resize(img, downsample_size, interpolation=CV2_RESIZE_METHOD)
        h, w, _ = img_for_poi.shape
        h_min, h_max, w_min, w_max = int(h * 0.2), int(h * 0.8), int(w * 0.2), int(w * 0.6)
        roi = img_for_poi[h_min:h_max, w_min:w_max].astype(np.float32)

        best_key, best_score = None, float("inf")
        scales = np.linspace(0.9, 1.1, 5, endpoint=True)
        for poi_key, cate_info in self.poi_cate_info.items():
            if self.info.categories:
                matches = any((poi_key_for(self.info, ctype) or 0) == poi_key for ctype in possible_ctypes)
            else:
                matches = any(match_prefix(ctype, poi_key) for ctype in possible_ctypes)
            if not matches:
                continue
            target_imgs = []
            for dx in range(-4, 5, 2):
                for dy in range(-4, 5, 2):
                    for s in scales:
                        size = (int(STD_POI_SIZE[0] * s), int(STD_POI_SIZE[1] * s))
                        composite = bg_rgba.copy()
                        composite.alpha_composite(cate_info.get_resized_image(size), (dx, dy))
                        small = cv2.resize(
                            np.array(composite)[..., :3], downsample_size, interpolation=CV2_RESIZE_METHOD
                        )
                        target_imgs.append(small[h_min:h_max, w_min:w_max])
            diffs = np.mean((np.array(target_imgs, dtype=np.float32) - roi) ** 2, axis=(1, 2, 3))
            poi_score = float(diffs.min())
            if poi_score < best_score:
                best_score, best_key = poi_score, poi_key
        return best_key, best_score

    def _match_poi_subicon_template(
        self, img: np.ndarray, best_poi_key: int, possible_ctypes: set[int]
    ) -> tuple[Attribute | Condition | None, float]:
        """Legacy template matcher for corner attribute/condition subicon."""
        downsample_size = (64, 64)
        resized = cv2.resize(img, downsample_size, interpolation=CV2_RESIZE_METHOD)
        h, w, _ = resized.shape
        roi = cv2.GaussianBlur(resized[int(h * 0.4) :, int(w * 0.4) :], (3, 3), 0)

        best_subicon, best_score = None, float("inf")
        scales = np.linspace(0.9, 1.1, 5, endpoint=True)
        subtypes = self.poi_cate_info[best_poi_key].subtypes
        for subicon, sub_info in subtypes.items():
            if not subicon or (self.info.categories and possible_ctypes.isdisjoint(sub_info.ctypes)):
                continue
            subicon_img = SUBICON_IMAGES[subicon]
            for s in scales:
                size = (int(downsample_size[0] * s * 0.3), int(downsample_size[1] * s * 0.3))
                target = np.array(subicon_img.resize(size, resample=Image.Resampling.NEAREST).convert("RGB"))
                target = cv2.GaussianBlur(target.astype(np.uint8), (3, 3), 0)
                th, tw = target.shape[:2]
                target = target[int(th * 0.1) : int(th * 0.9), int(tw * 0.1) : int(tw * 0.9)]
                _, match_val = match_template(roi, target, scales=(1.0, 1.0, 1))
                if match_val < best_score:
                    best_score, best_subicon = match_val, subicon

        has_empty_subtype = None in subtypes and (
            not self.info.categories or not possible_ctypes.isdisjoint(subtypes[None].ctypes)
        )
        if has_empty_subtype and best_score > self.config.subicon_template_match_threshold:
            best_subicon = None
        return best_subicon, best_score

    def _match_poi(
        self,
        map_img: np.ndarray,
        map_bg: np.ndarray,
        pos: Position,
        earth_shifting: int,
        nightlord: int | None = None,
    ) -> tuple[int, float]:
        """Recognize one POI at ``pos`` via CNN or legacy template matching."""
        if self.config.poi_algorithm == "cnn":
            return self._match_pois(map_img, map_bg, [pos], earth_shifting, nightlord)[pos]
        y0 = pos[1] - STD_POI_SIZE[1] // 2
        x0 = pos[0] - STD_POI_SIZE[0] // 2
        x1 = pos[0] - STD_POI_SIZE[1] // 2 + STD_POI_SIZE[0]
        img = map_img[y0 : y0 + STD_POI_SIZE[1], x0:x1]
        bg = map_bg[y0 : y0 + STD_POI_SIZE[1], x0:x1]

        nightlords = [nightlord] if nightlord is not None else self.info.all_nightlords
        possible_ctypes: set[int] = set()
        for nl in nightlords:
            possible_ctypes.update(self.info.possible_poi_types.get((earth_shifting, nl, pos), set()))

        best_key, base_score = self._match_poi_base_template(
            img, Image.fromarray(bg).convert("RGBA"), possible_ctypes
        )
        best_subicon, subicon_score = self._match_poi_subicon_template(img, best_key, possible_ctypes)

        subtypes = self.poi_cate_info[best_key].subtypes
        if self.info.categories:
            if best_subicon not in subtypes or possible_ctypes.isdisjoint(subtypes[best_subicon].ctypes):
                candidates = {
                    t for subtype in subtypes.values() for t in subtype.ctypes if t in possible_ctypes
                }
                return min(candidates, default=0), base_score
            return min(possible_ctypes & subtypes[best_subicon].ctypes), base_score
        best_ctype = sorted(subtypes[best_subicon].ctypes)[0]
        return best_ctype, base_score * subicon_score

    def _get_poi_background(
        self, earth_shifting: int
    ) -> tuple[np.ndarray, tuple[tuple[cv2.KeyPoint, ...], np.ndarray | None]]:
        """Return cached STD_MAP_SIZE POI background and its precomputed SIFT features."""
        cached = self._poi_bg_cache.get(earth_shifting)
        if cached is not None:
            return cached
        background = (
            terrain_image(6)
            if earth_shifting == 6
            else f"maps_poi_match/{MAG_BG_FOR_POI_MATCH_INDEX_MAP[earth_shifting]}.jpg"
        )
        map_bg = cv2.resize(open_cv2_image(background), STD_MAP_SIZE, interpolation=CV2_RESIZE_METHOD)
        target_features = compute_sift_features(map_bg, _ALIGN_REGION)
        cached = (map_bg, target_features)
        self._poi_bg_cache[earth_shifting] = cached
        return cached

    def _prepare_poi_image(self, img: np.ndarray, earth_shifting: int) -> tuple[np.ndarray, np.ndarray]:
        """Standard-size map aligned to its POI-matching background, and that background."""
        if img.shape[:2] != (STD_MAP_SIZE[1], STD_MAP_SIZE[0]):
            img = cv2.resize(img, STD_MAP_SIZE, interpolation=CV2_RESIZE_METHOD)
        map_bg, target_features = self._get_poi_background(earth_shifting)
        try:
            align_t = time.time()
            img = align_image(img, map_bg, _ALIGN_REGION, target_features=target_features)
            log.debug("MapDetector: Align map image time cost: %.4fs", time.time() - align_t)
            if self._reported_alignment_failure:
                log.info("MapDetector: Map image alignment recovered")
                self._reported_alignment_failure = False
        except Exception as e:
            if not self._reported_alignment_failure:
                log.warning("MapDetector: Align map image failed: %s", e, exc_info=True)
                self._reported_alignment_failure = True
        return img, map_bg

    def _poi_rgb_array(self, ctype: int) -> np.ndarray:
        """Cache RGB NumPy arrays for POI icons used in debug visualizations."""
        arr = self._poi_rgb_cache.get(ctype)
        if arr is None:
            arr = np.array(self.all_poi_images[ctype])[..., :3]
            self._poi_rgb_cache[ctype] = arr
        return arr

    def _score_pattern_candidate(
        self,
        pattern: MapPattern,
        poi_result: dict[Position, int],
        earth_shifting: int,
        empty_construction: Construct,
        optional_icon_types: frozenset[int],
    ) -> tuple[int, int]:
        """Return ``(score, error)`` for one candidate pattern against recognized POIs."""
        categories = self.info.categories
        score, error = 0, 0
        for pos, ctype in poi_result.items():
            subicon = poi_subicon_for(self.info, ctype)
            expect_ctype = pattern.pos_constructions.get(pos, empty_construction).type
            if categories:
                expected = [
                    c.type
                    for c in pattern.constructions_at(pos)
                    if c.type in self.all_poi_images and not (earth_shifting == 4 and c.is_underground)
                ]
                actual_key = poi_key_for(self.info, ctype)
                if expected and optional_icon_types.issuperset(expected):
                    point_error, negative_score = min(
                        _poi_match_penalty(
                            poi_key_for(self.info, candidate) == actual_key,
                            subicon,
                            poi_subicon_for(self.info, candidate),
                        )
                        for candidate in (0, *expected)
                    )
                    error += point_error
                    score -= negative_score
                    continue
                expect_ctype = max(
                    expected,
                    default=0,
                    key=lambda t: (
                        poi_key_for(self.info, t) == actual_key,
                        poi_subicon_for(self.info, t) == subicon,
                    ),
                )
            if expect_ctype not in self.all_poi_images:
                expect_ctype = 0
            expect_subicon = poi_subicon_for(self.info, expect_ctype)
            same_base = (
                poi_key_for(self.info, ctype) == poi_key_for(self.info, expect_ctype)
                if categories
                else has_same_base_icon(ctype, expect_ctype)
            )
            point_error, negative_score = _poi_match_penalty(same_base, subicon, expect_subicon)
            error += point_error
            score -= negative_score
        return score, error

    def _match_map_pattern(
        self,
        img: np.ndarray,
        earth_shifting: int,
        topk: int,
        *,
        nightlord: int | object | None = _UNSET,
    ) -> list[MapPatternMatchResult]:
        """Match aligned POIs against candidate patterns and return top-K sorted by error."""
        assert earth_shifting is not None, "earth_shifing should be provided when matching map pattern"

        t = time.time()
        img = cv2.resize(img, STD_MAP_SIZE, interpolation=CV2_RESIZE_METHOD)
        if nightlord is _UNSET:
            nightlord, _ = self._match_nightlord(img)
        img, map_bg = self._prepare_poi_image(img, earth_shifting)

        poi_result: dict[Position, int] = {}
        poi_result_img = img.copy()

        all_poi_pos: set[Position] = set()
        nightlords = [nightlord] if nightlord is not None else self.info.all_nightlords
        for nl in nightlords:
            all_poi_pos.update(self.info.all_poi_pos.get((earth_shifting, nl), set()))

        ratio = (
            self.config.poi_match_sample_ratio_w_nightlord
            if nightlord is not None
            else self.config.poi_match_sample_ratio_wo_nightlord
        )
        sample_num = max(8, int(len(all_poi_pos) * ratio))
        shuffled = list(all_poi_pos)
        random.shuffle(shuffled)
        positions = sorted(shuffled[:sample_num])

        matches = self._match_pois(img, map_bg, positions, earth_shifting, nightlord)
        for x, y in positions:
            ctype, _score = matches[(x, y)]
            poi_result[(x, y)] = ctype
            paste_cv2(
                poi_result_img,
                self._poi_rgb_array(ctype),
                (x - STD_POI_SIZE[0] // 2, y - STD_POI_SIZE[1] // 2),
            )
            cv2.circle(poi_result_img, (x, y), 2, (255, 0, 0), 3)

        self._last_debug_images = {"map_poi": img.copy(), "map_poi_result": poi_result_img}

        empty_construction = Construct(type=0, pos=0, is_display=False)
        optional_icon_types = (
            self.info.categories.optional_icon_types if self.info.categories else frozenset()
        )
        results = [
            MapPatternMatchResult(
                pattern=pattern,
                nightlord=nightlord,
                score=score,
                error=error,
            )
            for pattern in self.info.patterns
            if pattern.earth_shifting == earth_shifting
            and (nightlord is None or pattern.nightlord == nightlord)
            for score, error in (
                self._score_pattern_candidate(
                    pattern, poi_result, earth_shifting, empty_construction, optional_icon_types
                ),
            )
        ]
        results.sort(key=lambda x: (x.error, -x.score))
        best = results[:topk]
        log.info(
            "Match map pattern: return %s, time cost: %.4fs",
            [p.pattern.id for p in best],
            time.time() - t,
        )
        return best

    def _draw_overlay_image(
        self, match_result: MapPatternMatchResult, draw_size: tuple[int, int], result_index: int
    ) -> Image.Image:
        """Render the transparent annotation layer for one matched pattern."""
        t = time.time()
        width_scale = self.config.english_text_width_percent / 100 if self.language == "en_US" else 1.0
        env = OverlayRenderEnv(
            info=self.info,
            tr=self._tr,
            treasure_positions=self._treasure_positions,
            open_icon=open_pil_image,
            draw_icon_fn=draw_icon,
            draw_text_fn=draw_text,
            poi_key_fn=poi_key_for,
        )
        img = render_overlay_image(env, match_result, draw_size, result_index, width_scale=width_scale)
        log.info("Draw overlay image size: %s time cost: %.4fs", draw_size, time.time() - t)
        return img

    def _overlay_draw_size(self, param: MapDetectParam) -> tuple[int, int]:
        """Compute target overlay pixel dimensions from config and calibrated map region."""
        config = self.config
        if config.fixed_map_overlay_draw_size is not None:
            return tuple(config.fixed_map_overlay_draw_size)
        if config.map_overlay_draw_size_ratio is not None:
            return (
                int(param.map_region[2] * config.map_overlay_draw_size_ratio),
                int(param.map_region[3] * config.map_overlay_draw_size_ratio),
            )
        return STD_MAP_SIZE

    def _draw_known_patterns(self, param: MapDetectParam, ret: MapDetectResult) -> None:
        """Render explicitly requested pattern IDs without image matching."""
        patterns_by_id = {p.id: p for p in self.info.patterns}
        draw_size = self._overlay_draw_size(param)
        ret.patterns = []
        ret.pattern_errors = []
        ret.overlay_images = []
        for pattern_id in param.draw_pattern_ids or ():
            pattern = patterns_by_id.get(pattern_id)
            if pattern is None:
                log.error("MapDetector: Unknown map pattern %s", pattern_id)
                continue
            result = MapPatternMatchResult(pattern=pattern, nightlord=param.nightlord, score=0, error=0)
            ret.overlay_images.append(self._draw_overlay_image(result, draw_size, len(ret.patterns)))
            ret.patterns.append(pattern)
            ret.pattern_errors.append(result.error)

    def _detect_and_draw_patterns(self, param: MapDetectParam, img: np.ndarray, ret: MapDetectResult) -> None:
        """Match nightlord and map patterns, then render candidate overlays."""
        ret.nightlord, ret.nightlord_score = self._match_nightlord(img)
        results = self._match_map_pattern(
            img, param.earth_shifting, topk=param.return_pattern_topk, nightlord=ret.nightlord
        )
        ret.debug_images = dict(self._last_debug_images)
        draw_size = self._overlay_draw_size(param)
        ret.patterns = []
        ret.pattern_errors = []
        ret.overlay_images = []
        for i, result in enumerate(results):
            try:
                log.debug("MapDetector: Start to draw overlay image for pattern %s", result.pattern.id)
                overlay_img = self._draw_overlay_image(result, draw_size, i)
                ret.overlay_images.append(overlay_img)
                ret.patterns.append(result.pattern)
                ret.pattern_errors.append(result.error)
                # Count across matches: a default batch only has three candidates.
                self._draws_since_gc += 1
                if self._draws_since_gc == _GC_DRAW_INTERVAL:
                    self._draws_since_gc = 0
                    gc.collect()
            except Exception:
                if not self._reported_draw_failure:
                    log.exception("MapDetector: Failed to draw overlay for pattern %s", result.pattern.id)
                    self._reported_draw_failure = True

    def detect(self, param: MapDetectParam | None) -> MapDetectResult:
        """Execute the requested map detection stages for ``param``."""
        config = self.config
        ret = MapDetectResult()
        self._last_debug_images = {}
        if param is None or param.map_region is None:
            return ret
        if param.draw_pattern_ids is not None:
            self._draw_known_patterns(param, ret)
        if param.img is None:
            return ret

        img = param.img
        ret.img = img
        if param.do_match_full_map:
            full_map_error = self._match_full_map(img)
            ret.full_map_score = full_map_error
            ret.is_full_map = full_map_error <= config.full_map_error_threshold

        if param.do_match_earth_shifting:
            earth_shifting, earth_shifting_score = self._match_earth_shifting(img)
            if config.earth_shifting_algorithm == "ncc":
                if earth_shifting_score < config.earth_shifting_ncc_threshold:
                    earth_shifting = None
            elif earth_shifting_score > config.earth_shifting_error_threshold:
                earth_shifting = None
            ret.earth_shifting = earth_shifting
            ret.earth_shifting_score = earth_shifting_score

        if param.do_match_pattern:
            self._detect_and_draw_patterns(param, img, ret)

        if param.poi_positions:
            assert param.earth_shifting is not None, "earth_shifting should be provided when matching POIs"
            aligned, map_bg = self._prepare_poi_image(img, param.earth_shifting)
            matches = self._match_pois(
                aligned, map_bg, param.poi_positions, param.earth_shifting, param.nightlord
            )
            ret.poi_types = {pos: ctype for pos, (ctype, _) in matches.items()}
            ret.poi_scores = {pos: score for pos, (_, score) in matches.items()}
            ret.debug_images = {"map_poi": aligned}
        return ret
