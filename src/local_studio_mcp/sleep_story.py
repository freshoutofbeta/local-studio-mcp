"""Wrapper for Sleep Story Studio (``python -m sleep_studio render ...``).

``dry_run=True`` (default) never renders: it inspects the spec, probes the backend, lists voices
and ambient presets, and returns the exact command plus expected outputs. Full 2-hour renders
take hours; a ``preview=True`` render (~90 s of video) takes minutes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from .config import StudioConfig, StudioInputError, resolve_input_file, sanitize_filename
from .media import MediaError, ffprobe_info, run_cmd

MAX_CUSTOM_DURATION = 6 * 3600.0
PARTICLES = ("auto", "motes", "embers", "rain", "snow", "none")

_PROBE = r"""
import json, sys
out = {}
try:
    import sleep_studio
    out["version"] = getattr(sleep_studio, "__version__", "?")
    from sleep_studio.ambient import PRESET_DESCRIPTIONS
    from sleep_studio.tts import KNOWN_VOICES, cached_voices
    out["ambient_presets"] = PRESET_DESCRIPTIONS
    out["known_voices"] = KNOWN_VOICES
    out["cached_voices"] = cached_voices()
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"
import importlib.util
out["kokoro_importable"] = importlib.util.find_spec("kokoro") is not None
print("@@RESULT@@" + json.dumps(out))
"""


def studio_python(cfg: StudioConfig) -> str:
    return cfg.kokoro_python if cfg.kokoro_python and Path(cfg.kokoro_python).is_file() else sys.executable


def _env(cfg: StudioConfig) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(cfg.sleep_story_dir), env.get("PYTHONPATH", "")) if p)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _parse_marked(stdout: str) -> dict | None:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("@@RESULT@@"):
            return json.loads(line[len("@@RESULT@@"):])
    return None


def probe_backend(cfg: StudioConfig) -> dict:
    if not cfg.sleep_story_dir or not Path(cfg.sleep_story_dir).is_dir():
        return {"available": False, "reason": "SLEEP_STORY_STUDIO_DIR not set / not found"}
    py = studio_python(cfg)
    try:
        proc = run_cmd([py, "-c", _PROBE], timeout=90, cwd=cfg.sleep_story_dir, env=_env(cfg))
    except MediaError as exc:
        return {"available": False, "python": py, "reason": str(exc)}
    data = _parse_marked(proc.stdout) or {"error": (proc.stderr or "probe failed").strip()[-400:]}
    data.update(python=py, studio_dir=str(cfg.sleep_story_dir), available="error" not in data)
    return data


def list_specs(cfg: StudioConfig) -> list[str]:
    root = Path(cfg.sleep_story_dir or "") / "episodes"
    if not root.is_dir():
        return []
    return sorted(str(p) for p in root.iterdir() if p.suffix.lower() in (".json", ".md") and p.is_file())


def resolve_spec(cfg: StudioConfig, spec: str) -> Path:
    s = (spec or "").strip()
    if not s:
        raise StudioInputError("spec is required (path to an episode .json/.md, or an episode id)")
    p = Path(s).expanduser()
    if not p.is_absolute() and not p.exists() and cfg.sleep_story_dir:
        for cand in (Path(cfg.sleep_story_dir) / s, Path(cfg.sleep_story_dir) / "episodes" / s,
                     Path(cfg.sleep_story_dir) / "episodes" / f"{s}.json",
                     Path(cfg.sleep_story_dir) / "episodes" / f"{s}.md"):
            if cand.is_file():
                return cand.resolve()
    return resolve_input_file(p, what="episode spec")


def summarize_spec(path: Path) -> dict:
    """Lightweight, dependency-free read of an episode spec (JSON or Markdown)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        chapters = data.get("chapters", [])

        def words(seg) -> int:
            return len((seg.get("text", "") if isinstance(seg, dict) else str(seg)).split())

        wc = sum(words(s) for c in chapters for s in c.get("segments", [])) + sum(words(s) for s in data.get("conclusion", []))
        return {"id": data.get("id") or path.stem, "title": data.get("title"),
                "voice": (data.get("narrator") or {}).get("voice"),
                "speed": (data.get("narrator") or {}).get("speed"),
                "ambient_preset": (data.get("ambient") or {}).get("preset"),
                "chapters": [c.get("title") for c in chapters], "chapter_count": len(chapters), "word_count": wc,
                "estimated_narration_min": round(wc / 2.3 / 60, 1)}
    fm = {}
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            k, _, v = line.partition(":")
            fm[k.strip()] = v.strip()
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), None)
    chapters = [ln[3:].strip() for ln in text.splitlines() if ln.startswith("## ")]
    wc = len(re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S).split())
    return {"id": fm.get("id") or path.stem, "title": title, "voice": fm.get("voice"),
            "ambient_preset": fm.get("ambient_preset"), "chapters": chapters, "chapter_count": len(chapters),
            "word_count": wc, "estimated_narration_min": round(wc / 2.3 / 60, 1)}


def render_sleep_story(cfg: StudioConfig, *, spec: str | None = None, dry_run: bool = True, preview: bool = True,
                       opening_clip: str | None = None, duration: float | None = None, voice: str | None = None,
                       ambient: str | None = None, particles: str | None = None, offline: bool = True,
                       output_subdir: str | None = None, timeout_sec: float = 3 * 3600) -> dict:
    t0 = time.perf_counter()
    backend = probe_backend(cfg)
    base = {"tool": "render_sleep_story", "dry_run": bool(dry_run), "backend": backend}
    if not backend.get("available"):
        return {**base, "ok": False, "error_type": "BackendUnavailable",
                "error": "Sleep Story Studio is not available: " + str(backend.get("reason") or backend.get("error")),
                "setup": "Sleep Story Studio is a separate, currently unpublished companion tool. If you have a checkout, set SLEEP_STORY_STUDIO_DIR to it (and KOKORO_PYTHON for narration)."}
    if not spec:
        return {**base, "ok": dry_run, "available_specs": list_specs(cfg),
                **({"error": "spec is required to render"} if not dry_run else
                   {"note": "Pass spec=<path or episode id> to plan a render."})}

    spec_path = resolve_spec(cfg, spec)
    summary = summarize_spec(spec_path)
    presets = backend.get("ambient_presets") or {}
    voices = backend.get("known_voices") or {}
    if voice and voices and voice not in voices:
        raise StudioInputError(f"unknown voice {voice!r}; choose from {sorted(voices)}")
    if ambient and presets and ambient not in presets:
        raise StudioInputError(f"unknown ambient preset {ambient!r}; choose from {sorted(presets)}")
    if particles and particles not in PARTICLES:
        raise StudioInputError(f"particles must be one of {PARTICLES}")
    clip = str(resolve_input_file(opening_clip, what="opening clip")) if opening_clip else None
    if duration is not None:
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            raise StudioInputError("duration must be a number of seconds") from None
        if not 10.0 <= duration <= MAX_CUSTOM_DURATION:
            raise StudioInputError(f"duration must be between 10 and {MAX_CUSTOM_DURATION:g} seconds")

    mode = "preview" if preview else "full"
    sub = sanitize_filename(output_subdir) if output_subdir else f"{sanitize_filename(summary['id'])}_{mode}"
    out_dir = (cfg.output_dir / "sleep-story" / sub).resolve()
    py = studio_python(cfg)
    cmd = [py, "-m", "sleep_studio", "render", str(spec_path), "--out", str(out_dir)]
    if preview:
        cmd.append("--preview")
    if offline:
        cmd.append("--offline")
    if clip:
        cmd += ["--opening-clip", clip]
    if voice:
        cmd += ["--voice", voice]
    if ambient:
        cmd += ["--ambient", ambient]
    if particles:
        cmd += ["--particles", particles]
    if duration:
        cmd += ["--duration", f"{duration:g}"]
    ep_id = summary["id"]
    expected = {"video": str(out_dir / f"{ep_id}_{mode}.mp4"), "qa_report": str(out_dir / "qa_report.json"),
                "upload_package_dir": str(out_dir)}
    plan = {"spec_path": str(spec_path), "spec": summary, "mode": mode, "command": cmd,
            "command_shell": " ".join(_q(c) for c in cmd), "cwd": str(cfg.sleep_story_dir),
            "env": {"PYTHONPATH": str(cfg.sleep_story_dir)}, "expected_outputs": expected,
            "estimated_video_duration_sec": duration or (90.0 if preview else 7200.0),
            "readiness": {"ffmpeg": bool(shutil.which("ffmpeg")), "studio_importable": True,
                          "kokoro_importable": backend.get("kokoro_importable", False),
                          "voices_cached": backend.get("cached_voices", []),
                          "gemini_art": "disabled (offline painter)" if offline else
                          ("GEMINI_API_KEY set" if os.environ.get("GEMINI_API_KEY") else "no GEMINI_API_KEY")}}

    if dry_run:
        info_lines: list[str] = []
        try:
            proc = run_cmd([py, "-m", "sleep_studio", "info", str(spec_path)], timeout=120,
                           cwd=cfg.sleep_story_dir, env=_env(cfg))
            info_lines = [ln.rstrip() for ln in (proc.stdout or "").splitlines()
                          if ln.strip() and "GEMINI_API_KEY" not in ln]
            if proc.returncode != 0:
                info_lines.append("info failed: " + (proc.stderr or "").strip()[-300:])
        except MediaError as exc:
            info_lines.append(str(exc))
        return {**base, "ok": True, **plan, "studio_info": info_lines,
                "note": "dry run: nothing was rendered. Call again with dry_run=false to render.",
                "elapsed_sec": round(time.perf_counter() - t0, 3)}

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = run_cmd(cmd, timeout=timeout_sec, cwd=cfg.sleep_story_dir, env=_env(cfg))
    except MediaError as exc:
        return {**base, "ok": False, **plan, "error_type": "RenderFailed", "error": str(exc)}
    video = Path(expected["video"])
    if not video.is_file():
        found = sorted(out_dir.glob("*.mp4"))
        video = found[0] if found else video
    qa = None
    qa_path = Path(expected["qa_report"])
    if qa_path.is_file():
        try:
            qa = json.loads(qa_path.read_text())
        except json.JSONDecodeError:
            qa = None
    info = ffprobe_info(video)
    ok = proc.returncode == 0 and info["exists"] and bool(info["duration_sec"])
    return {**base, "ok": ok, **plan, "returncode": proc.returncode, "output_path": str(video),
            "outputs": sorted(str(p) for p in out_dir.iterdir()), "ffprobe": info,
            "qa_passed": (qa or {}).get("passed"), "log_tail": (proc.stdout or "").splitlines()[-15:],
            **({"stderr_tail": (proc.stderr or "").strip()[-800:]} if proc.returncode else {}),
            "elapsed_sec": round(time.perf_counter() - t0, 3)}


def _q(s: str) -> str:
    return s if re.fullmatch(r"[A-Za-z0-9_./:=+-]+", s) else "'" + s.replace("'", "'\\''") + "'"
