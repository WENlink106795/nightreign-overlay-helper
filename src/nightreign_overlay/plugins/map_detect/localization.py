"""Map rendering translations and per-ID Chinese fallback for localized names."""

from __future__ import annotations

import csv
from pathlib import Path

from nightreign_overlay.core.i18n import FALLBACK_LANGUAGE, Translator, translator
from nightreign_overlay.plugins.map_detect.resources import VANILLA, get_data_path

I18N_DIR = Path(__file__).parent / "i18n"
NAMES_DIR = Path(get_data_path("i18n"))


def rendering_translator(language: str | None = None) -> Translator:
    """Load map-detect YAML strings for ``language`` with Chinese fallback."""
    localized = Translator(language or translator().language)
    localized.load_dir("map_detect", I18N_DIR)
    return localized


def _merge_name_csv(names: dict[int, str], path: Path) -> None:
    """Read non-blank ``id,name`` rows from ``path`` into ``names`` when present."""
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["name"]
            if name and name.strip():
                names[int(row["id"])] = name


def _load_directory_names(names: dict[int, str], directory: Path, languages: tuple[str, ...]) -> None:
    """Overlay fallback and requested language CSVs from a single name-table directory."""
    for code in languages:
        _merge_name_csv(names, directory / f"{code}-names.csv")


def load_names(
    language: str,
    directory: Path | None = None,
    *,
    game_version: str = VANILLA,
) -> dict[int, str]:
    """Load localized construct/boss/terrain names with per-ID Chinese fallback."""
    names: dict[int, str] = {}
    languages = tuple(dict.fromkeys((FALLBACK_LANGUAGE, language)))
    # Custom directories override the bundled vanilla + version overlay lookup.
    if directory is not None:
        _load_directory_names(names, directory, languages)
        return names
    _load_directory_names(names, NAMES_DIR / VANILLA, languages)
    if game_version != VANILLA:
        _load_directory_names(names, NAMES_DIR / game_version, languages)
    return names
