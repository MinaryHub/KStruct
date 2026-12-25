"""Per-user preferences (recent files, last folder, window layout) as a small JSON file
in the data folder, plus the autosave used for crash recovery."""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

from kstruct.paths import data_dir, write_text

log = logging.getLogger(__name__)
MAX_RECENT = 8
AUTOSAVE_MINUTES = 3


def prefs_path() -> Path:
    return data_dir() / "prefs.json"


def autosave_path() -> Path:
    """This process's autosave file. Two windows of the program do not share one: each
    holds the lock beside its own, so neither offers to "recover" nor removes the work of
    the other while that is still running."""
    return _slot()


def load_prefs() -> dict:
    path = prefs_path()
    try:
        prefs = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    except (OSError, ValueError) as e:
        log.warning("prefs unreadable (%s): %s", path, e)
        return {}
    return prefs if isinstance(prefs, dict) else {}


def save_prefs(prefs: dict) -> None:
    try:
        write_text(prefs_path(), json.dumps(prefs, ensure_ascii=False, indent=2))
    except (OSError, UnicodeError) as e:
        log.warning("cannot write prefs: %s", e)


def _is_there(path: str, folder: bool = False) -> bool:
    """Whether a remembered file is still there. False as well when it cannot be asked: a
    network drive that is not connected raises, and kept the program from starting."""
    try:
        return Path(path).is_dir() if folder else Path(path).is_file()
    except (OSError, ValueError, TypeError):
        return False


def _recent(prefs: dict) -> list[str]:
    items = prefs.get("recent")
    return [p for p in items if isinstance(p, str)] if isinstance(items, list) else []


def recent_files() -> list[Path]:
    return [Path(p) for p in _recent(load_prefs()) if _is_there(p)]


def remember_file(path: Path) -> None:
    prefs = load_prefs()
    items = [str(path)] + [p for p in _recent(prefs) if p != str(path)]
    prefs["recent"] = items[:MAX_RECENT]
    prefs["last_dir"] = str(path.parent)
    save_prefs(prefs)


def last_dir() -> str:
    d = load_prefs().get("last_dir", "")
    return d if d and _is_there(d, folder=True) else ""


def set_window_state(geometry: bytes, splitter: list[int]) -> None:
    prefs = load_prefs()
    prefs["geometry"] = geometry.hex()
    prefs["splitter"] = list(splitter)
    save_prefs(prefs)


def window_state() -> tuple[bytes | None, list[int] | None]:
    prefs = load_prefs()
    geometry, sizes = prefs.get("geometry"), prefs.get("splitter")
    if not (isinstance(sizes, list) and all(isinstance(v, int) for v in sizes)):
        sizes = None
    try:
        return (bytes.fromhex(geometry) if geometry else None), sizes
    except (ValueError, TypeError):
        return None, sizes


def theme() -> str:
    """'light' or 'dark' (the look the user chose last)."""
    return "dark" if load_prefs().get("theme") == "dark" else "light"


def set_theme(name: str) -> None:
    prefs = load_prefs()
    prefs["theme"] = name
    save_prefs(prefs)


def text_size() -> str:
    """A key of ui.theme.TEXT_SIZES."""
    from kstruct.ui.theme import TEXT_SIZES

    size = load_prefs().get("text_size", "normal")
    return size if size in TEXT_SIZES else "normal"


def set_text_size(size: str) -> None:
    prefs = load_prefs()
    prefs["text_size"] = size
    save_prefs(prefs)


def contrast() -> bool:
    """High-contrast colours (of the light or the dark look)."""
    return bool(load_prefs().get("contrast", False))


def set_contrast(on: bool) -> None:
    prefs = load_prefs()
    prefs["contrast"] = bool(on)
    save_prefs(prefs)


def colorblind() -> bool:
    """Colour maps that stay readable with red-green colour blindness (result view)."""
    return bool(load_prefs().get("colorblind", False))


def set_colorblind(on: bool) -> None:
    prefs = load_prefs()
    prefs["colorblind"] = bool(on)
    save_prefs(prefs)


def language() -> str:
    """'ko' or 'en' (applied at start-up; changing it needs a restart)."""
    from kstruct.i18n import DEFAULT, LANGUAGES

    lang = load_prefs().get("language", DEFAULT)
    return lang if isinstance(lang, str) and lang in LANGUAGES else DEFAULT


def set_language(lang: str) -> None:
    prefs = load_prefs()
    prefs["language"] = lang
    save_prefs(prefs)


# --- autosave ---------------------------------------------------------------------------


_lock: tuple[Path, object] | None = None  # (autosave file, its QLockFile)
MAX_SLOTS = 20


def _slot(skip: Path | None = None) -> Path:
    global _lock
    folder = data_dir()
    if _lock is not None and _lock[0].parent == folder and skip is None:
        return _lock[0]
    from PySide6.QtCore import QLockFile

    slots = [folder / f"autosave{f'-{i}' if i else ''}.kst" for i in range(MAX_SLOTS)]
    # one left by a program that is gone comes first: it is waiting to be recovered
    for path in sorted(slots, key=lambda p: not p.is_file()):
        if path == skip or (skip is not None and path.is_file()):
            continue
        lock = QLockFile(str(path.with_suffix(".lock")))
        lock.setStaleLockTime(0)  # only a dead owner makes it stale, not its age
        if lock.tryLock(0):
            if _lock is not None:
                _lock[1].unlock()
            _lock = (path, lock)
            return path
    return slots[0]  # an unwritable folder: nothing to protect either


def set_autosave_aside() -> None:
    """Keep the pending autosave for the next start; this session writes to another."""
    _slot(skip=autosave_path())


def discard_damaged_autosave() -> None:
    """An autosave that cannot be read is moved out of the way, not deleted: someone who
    knows the format may still get the work out of it."""
    path = autosave_path()
    try:
        path.replace(path.with_suffix(".damaged"))
    except OSError as e:
        log.warning("cannot set the damaged autosave aside: %s", e)
    clear_autosave()


def write_autosave(project, source: Path | None) -> Path:
    from kstruct.project_io import save_project

    path = autosave_path()
    save_project(project, path)
    meta = {"source": str(source) if source else None, "time": dt.datetime.now().isoformat()}
    write_text(path.with_suffix(".json"), json.dumps(meta))
    return path


def pending_autosave() -> dict | None:
    """{"path", "source", "time"} when an autosave from an unclean exit is present."""
    path = autosave_path()
    if not path.is_file():
        return None
    meta_path = path.with_suffix(".json")
    try:
        meta = json.loads(meta_path.read_text("utf-8")) if meta_path.is_file() else {}
    except (OSError, ValueError):
        meta = {}
    meta = meta if isinstance(meta, dict) else {}
    source = meta.get("source")
    return {
        "path": path,
        "source": source if isinstance(source, str) else None,
        "time": str(meta.get("time") or ""),
    }


def clear_autosave() -> None:
    for p in (autosave_path(), autosave_path().with_suffix(".json")):
        try:
            p.unlink(missing_ok=True)
        except OSError as e:
            log.warning("cannot remove autosave %s: %s", p, e)


# --- updates ----------------------------------------------------------------------------


def auto_update() -> bool:
    """Check for a new release at start-up (on unless the user turned it off)."""
    return bool(load_prefs().get("auto_update", True))


def set_auto_update(on: bool) -> None:
    prefs = load_prefs()
    prefs["auto_update"] = bool(on)
    save_prefs(prefs)


def github_token() -> str:
    """Token for the private release repository (stored as plain text in prefs.json,
    which lives in the user's own data folder)."""
    return str(load_prefs().get("github_token") or "")


def set_github_token(value: str) -> None:
    prefs = load_prefs()
    if value:
        prefs["github_token"] = value
    else:
        prefs.pop("github_token", None)
    save_prefs(prefs)


def update_check_due(hours: float) -> bool:
    last = load_prefs().get("last_update_check")
    try:
        when = dt.datetime.fromisoformat(last).replace(tzinfo=None) if last else None
    except (ValueError, TypeError):
        when = None
    return when is None or dt.datetime.now() - when > dt.timedelta(hours=hours)


def mark_update_checked() -> None:
    prefs = load_prefs()
    prefs["last_update_check"] = dt.datetime.now().isoformat(timespec="seconds")
    save_prefs(prefs)
