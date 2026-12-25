"""Per-user folders (logs, user material library) and the application log.

Everything the app writes outside the project file lives under one folder:
  Windows  %APPDATA%\\KStruct
  macOS    ~/Library/Application Support/KStruct
  Linux    $XDG_DATA_HOME/kstruct (default ~/.local/share/kstruct)
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import platform
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from kstruct.i18n import tr

APP_NAME = "KStruct"
LOG_NAME = "kstruct.log"


def data_dir() -> Path:
    override = os.environ.get("KSTRUCT_DATA_DIR")
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / APP_NAME
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "kstruct"
    base.mkdir(parents=True, exist_ok=True)
    return base


def write_text(path: Path, text: str) -> None:
    """Write a small settings file so that a failure half-way leaves the old one."""
    data = text.encode("utf-8")
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def keep_damaged(path: Path) -> None:
    """Put a file that cannot be read aside as .bak before it is written anew."""
    try:
        os.replace(path, path.with_name(path.name + ".bak"))
    except OSError as e:
        logging.getLogger(__name__).warning("cannot put %s aside: %s", path, e)


@contextmanager
def replacing(path: Path) -> Iterator[Path]:
    """A temporary file beside `path` that takes its place when the block ends without an
    error. A full disk or a file held open by another program then costs neither the file
    that was there nor a half-written one left in its place (OSError is raised)."""
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.part{path.suffix}")  # the suffix: some writers look
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def with_extension(path: str | Path, extension: str) -> Path:
    """The file name with the extension added unless it has it. (Path.with_suffix would
    turn "bracket_v1.2" into "bracket_v1.kst" — over version 1's file.)"""
    path = Path(path)
    if path.suffix.lower() == extension.lower():
        return path
    return path.with_name(path.name + extension)


def log_path() -> Path:
    return data_dir() / LOG_NAME


def user_materials_path() -> Path:
    return data_dir() / "materials.json"


def templates_path() -> Path:
    """Saved condition templates (kstruct/templates.py)."""
    return data_dir() / "templates.json"


def setup_logging() -> Path | None:
    """Rotating log file in the data folder (plus stderr when there is a console).
    Returns the log path. Safe to call more than once."""
    root = logging.getLogger()
    try:
        path = log_path()
    except OSError:  # the data folder cannot be made: keep going without a file
        path = None
    if any(getattr(h, "kstruct_file", False) for h in root.handlers):
        return path
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        if path is None:
            raise OSError("no data folder")
        handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(fmt)
        handler.kstruct_file = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    except OSError:  # read-only home etc.: keep going without a file
        pass
    if sys.stderr is not None:
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(fmt)
        root.addHandler(console)
    from kstruct import build_info

    logging.getLogger("kstruct").info(
        "KStruct %s, Python %s, %s %s, frozen=%s",
        build_info(),
        platform.python_version(),
        platform.system(),
        platform.release(),
        getattr(sys, "frozen", False),
    )
    return path


def install_excepthook() -> None:
    """Log every unhandled exception; the UI adds a dialog on top of this."""
    previous = sys.excepthook

    def hook(exc_type, exc, tb):
        logging.getLogger("kstruct").critical("unhandled exception", exc_info=(exc_type, exc, tb))
        previous(exc_type, exc, tb)

    sys.excepthook = hook


def environment_summary() -> str:
    from kstruct import build_info

    return (
        f"KStruct {build_info()}\n"
        f"Python {platform.python_version()}\n"
        f"{platform.system()} {platform.release()} ({platform.machine()})\n"
        f"frozen={getattr(sys, 'frozen', False)}\n"
        f"data folder: {data_dir()}\n"
    )


def notices_text() -> str:
    """Third-party notices shipped with the app (repo root in development)."""
    candidates = [
        Path(getattr(sys, "_MEIPASS", "")) / "THIRD_PARTY_NOTICES.md",
        Path(sys.executable).parent / "THIRD_PARTY_NOTICES.md",
        Path(__file__).resolve().parents[2] / "THIRD_PARTY_NOTICES.md",
    ]
    for c in candidates:
        try:
            if c.is_file():
                return c.read_text("utf-8")
        except OSError:
            continue
    return tr("THIRD_PARTY_NOTICES.md 파일을 찾을 수 없습니다.")
