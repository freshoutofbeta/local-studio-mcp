"""Runtime configuration (env vars + PATH discovery) and strict input validation helpers."""

from __future__ import annotations

import importlib.util
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

# Optional backends are never looked up in hard-coded locations. They are enabled by environment
# variables, or (for gemini_slice.py) by standard PATH discovery. With nothing configured the server
# still works (built-in ambience + FFmpeg slicing).
GEMINI_SLICE_EXECUTABLE = "gemini_slice.py"  # looked up on PATH when GEMINI_SLICE_PATH is unset
TINYASR_EXECUTABLE = "tinyasr-cli"  # looked up on PATH when LOCAL_STUDIO_TINYASR_BIN is unset
DEFAULT_MAX_DURATION_SEC = 600.0

_DISABLED = {"", "none", "off", "0", "false", "disabled"}
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_MEDIA_EXTS = {".wav", ".mp3", ".mp4", ".m4a", ".flac", ".ogg", ".mov", ".mkv", ".webm", ".png", ".jpg",
               ".jpeg", ".json", ".txt", ".csv", ".pdf", ".xlsx"}
MAX_FILENAME_LEN = 120


class StudioInputError(ValueError):
    """Raised when a tool argument fails validation. The message is safe to show to the client."""


# --------------------------------------------------------------------------- discovery helpers
def _env_value(env: Mapping[str, str], key: str) -> str | None:
    """Return the raw env value, ``""`` when explicitly disabled, or ``None`` when unset."""
    if key not in env:
        return None
    val = env[key].strip()
    return "" if val.lower() in _DISABLED else val


def _env_path(env: Mapping[str, str], key: str) -> Path | None:
    """Path from an env var; ``None`` when unset or explicitly disabled. No built-in default location."""
    val = _env_value(env, key)
    return Path(val).expanduser() if val else None


def _discover_gemini_slice(env: Mapping[str, str]) -> Path | None:
    """GEMINI_SLICE_PATH if set, else ``gemini_slice.py`` found on PATH (disabled by ``off``/``none``)."""
    val = _env_value(env, "GEMINI_SLICE_PATH")
    if val == "":
        return None
    if val is not None:
        return Path(val).expanduser()
    found = shutil.which(GEMINI_SLICE_EXECUTABLE, path=env.get("PATH"))
    return Path(found) if found else None


def _discover_tinyasr(env: Mapping[str, str]) -> Path | None:
    """LOCAL_STUDIO_TINYASR_BIN if set, else ``tinyasr-cli`` found on PATH (disabled by ``off``/``none``)."""
    val = _env_value(env, "LOCAL_STUDIO_TINYASR_BIN")
    if val == "":
        return None
    if val is not None:
        return Path(val).expanduser()
    found = shutil.which(TINYASR_EXECUTABLE, path=env.get("PATH"))
    return Path(found) if found else None


def _module_importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _default_output_dir() -> Path:
    cwd = Path.cwd()
    if os.access(cwd, os.W_OK):
        return cwd / "local-studio-output"
    return Path(tempfile.gettempdir()) / "local-studio-output"


@dataclass
class StudioConfig:
    output_dir: Path
    sleep_story_dir: Path | None = None
    pr_demo_dir: Path | None = None
    gemini_slice_path: Path | None = None
    gemini_slice_python: str = sys.executable
    kokoro_python: str | None = None
    tinyasr_bin: Path | None = None
    tinyasr_models_dir: Path | None = None
    tinyasr_threads: int | None = None
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "StudioConfig":
        env = os.environ if env is None else env

        out = _env_value(env, "LOCAL_STUDIO_OUTPUT_DIR")
        output_dir = Path(out).expanduser() if out else _default_output_dir()

        gs_py = _env_value(env, "GEMINI_SLICE_PYTHON") or sys.executable

        k_py = _env_value(env, "KOKORO_PYTHON")
        if k_py is None and _module_importable("kokoro"):
            k_py = sys.executable
        kokoro_python = k_py or None

        raw_max = (env.get("LOCAL_STUDIO_MAX_DURATION_SEC") or "").strip()  # numeric: "0" is invalid, not "off"
        max_sec = DEFAULT_MAX_DURATION_SEC
        if raw_max:
            try:
                max_sec = float(raw_max)
            except ValueError as exc:
                raise StudioInputError(f"LOCAL_STUDIO_MAX_DURATION_SEC must be a number, got {raw_max!r}") from exc
            if not math.isfinite(max_sec) or max_sec < 1.0:
                raise StudioInputError("LOCAL_STUDIO_MAX_DURATION_SEC must be a finite number >= 1")

        raw_threads = (env.get("LOCAL_STUDIO_TINYASR_THREADS") or "").strip()
        tinyasr_threads = None
        if raw_threads:
            try:
                tinyasr_threads = int(raw_threads)
            except ValueError as exc:
                raise StudioInputError(f"LOCAL_STUDIO_TINYASR_THREADS must be an integer, got {raw_threads!r}") from exc
            if not 1 <= tinyasr_threads <= 256:
                raise StudioInputError("LOCAL_STUDIO_TINYASR_THREADS must be between 1 and 256")

        return cls(
            output_dir=output_dir.resolve(),
            sleep_story_dir=_env_path(env, "SLEEP_STORY_STUDIO_DIR"),
            pr_demo_dir=_env_path(env, "PR_DEMO_STUDIO_DIR"),
            gemini_slice_path=_discover_gemini_slice(env),
            gemini_slice_python=gs_py,
            kokoro_python=kokoro_python,
            tinyasr_bin=_discover_tinyasr(env),
            tinyasr_models_dir=_env_path(env, "LOCAL_STUDIO_TINYASR_MODELS_DIR"),
            tinyasr_threads=tinyasr_threads,
            max_duration_sec=max_sec,
        )

    def ensure_output_dir(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir

    def to_dict(self) -> dict:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


# --------------------------------------------------------------------------- validation helpers
def sanitize_filename(name: str, default: str = "output") -> str:
    """Reduce a single path component to ``[A-Za-z0-9._-]``, no leading dots, bounded length."""
    cleaned = _SAFE_CHARS.sub("_", str(name).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ -")
    if cleaned in {"", ".", ".."}:
        cleaned = _SAFE_CHARS.sub("_", default).strip("._ -") or "output"
    return cleaned[:MAX_FILENAME_LEN]


def _with_ext(name: str, ext: str) -> str:
    if not ext:
        return name
    ext = ext if ext.startswith(".") else f".{ext}"
    ext = ext.lower()
    p = Path(name)
    if p.suffix.lower() == ext:
        return name
    if p.suffix.lower() in _MEDIA_EXTS:
        return p.stem + ext
    return name + ext


def resolve_output_path(output_dir: str | Path, filename: str | None, default_name: str, ext: str) -> Path:
    """Resolve a client-supplied output name to a safe path *inside* ``output_dir``.

    * ``None`` / empty -> ``default_name``.
    * Any ``..`` component is rejected outright (no silent rewriting of traversal attempts).
    * Absolute paths are accepted only when they already point inside ``output_dir``.
    * Relative sub-directories are allowed; every component is sanitised.
    * The extension is forced to ``ext``. Parent directories are created.
    """
    root = Path(output_dir).expanduser().resolve()
    raw = (filename or "").strip()
    if not raw:
        raw = default_name
    if "\x00" in raw:
        raise StudioInputError("output name contains a NUL byte")
    norm = raw.replace("\\", "/")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise StudioInputError(f"path traversal is not allowed in output names: {filename!r}")

    if norm.startswith("/") or re.match(r"^[A-Za-z]:/", norm):
        candidate = Path(raw).expanduser().resolve()
        try:
            rel = candidate.relative_to(root)
        except ValueError:
            raise StudioInputError(
                f"absolute output paths must be inside the output directory {root}: {filename!r}") from None
        parts = list(rel.parts)
        if not parts:
            raise StudioInputError("output path must name a file, not the output directory itself")

    if not parts:
        parts = [default_name]
    safe = [sanitize_filename(p, default=default_name) for p in parts]
    safe[-1] = _with_ext(safe[-1], ext)
    target = root.joinpath(*safe).resolve()
    try:
        target.relative_to(root)
    except ValueError:  # e.g. a symlinked sub-directory pointing elsewhere
        raise StudioInputError(f"output path escapes the output directory: {filename!r}") from None
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def validate_duration(seconds, max_sec: float = DEFAULT_MAX_DURATION_SEC, min_sec: float = 1.0) -> float:
    """Coerce ``seconds`` to float and enforce ``min_sec <= seconds <= max_sec``."""
    if isinstance(seconds, bool):
        raise StudioInputError("duration must be a number of seconds")
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        raise StudioInputError(f"duration must be a number of seconds, got {seconds!r}") from None
    if not math.isfinite(val):
        raise StudioInputError("duration must be finite")
    if val < min_sec:
        raise StudioInputError(f"duration {val:g}s is below the minimum of {min_sec:g}s")
    if val > max_sec:
        raise StudioInputError(
            f"duration {val:g}s exceeds the cap of {max_sec:g}s (raise LOCAL_STUDIO_MAX_DURATION_SEC to allow more)")
    return val


def resolve_input_file(path: str | Path, *, what: str = "input") -> Path:
    """Expand and resolve an input path and require that it is an existing regular file."""
    if not path or not str(path).strip():
        raise StudioInputError(f"{what} path is required")
    p = Path(str(path).strip()).expanduser().resolve()
    if not p.is_file():
        raise StudioInputError(f"{what} file not found: {p}")
    return p


def which(name: str) -> str | None:
    return shutil.which(name)
